"""Exercise a running CPU server using its demo recording. Requires requests and websocket-client."""

import argparse
import base64
import io
import json
import re
import time
import wave
from contextlib import closing
from pathlib import Path
from urllib.parse import urljoin

import requests
import websocket


DEMO_WAV = "models/sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16/test_wavs/example.wav"


def check_web(http, base, v3_baseline):
    page = http.get(base, timeout=10)
    page.raise_for_status()
    assert page.headers["Content-Type"].startswith("text/html")
    for name in ("app.js", "styles.css", "audio-processor.js"):
        asset = http.get(urljoin(base, name), timeout=10)
        asset.raise_for_status()
        assert asset.content and "text/html" not in asset.headers["Content-Type"], name
    match = re.search(r'href="([^"]+\.wav)"', page.text)
    assert match, "Missing demo WAV link"
    download_url = urljoin(base, match[1])
    assert download_url == urljoin(base, DEMO_WAV), download_url
    fixture = (Path(__file__).resolve().parents[1] / DEMO_WAV).read_bytes()
    download = http.get(download_url, timeout=10)
    if v3_baseline and download.status_code == 404:
        print("GET / and assets OK; legacy demo WAV returned 404, using the repository fixture")
        return fixture
    download.raise_for_status()
    assert download.headers["Content-Type"].startswith("audio/") and download.content == fixture
    print("GET /, app.js, styles.css, audio-processor.js and demo WAV OK")
    return download.content


def check_status(http, base, v3_baseline):
    def get(path):
        response = http.get(base + path, timeout=10)
        response.raise_for_status()
        return response

    live = get("healthz").json()
    assert live["status"] == "ok" and live["provider"] == "cpu" and live["threads"] > 0, live
    ready = get("readyz").json()
    assert ready == get("health").json() and ready["status"] == "ok", ready
    assert ready["provider"] == "cpu" and ready["recognizer_ready"] and ready["vad_ready"], ready
    if not v3_baseline:
        assert ready["model"] == "gigaam-v4-ctc", ready
    assert "# TYPE gigaam_requests_total counter" in get("metrics").text
    print("GET /healthz, /readyz, /health and /metrics OK")


def check_transcriptions(http, base, wav, duration, v3_baseline):
    def post(path, audio=wav, **fields):
        if v3_baseline:
            # v3 could return a completed response before releasing its only HTTP slot.
            time.sleep(0.05)
        return http.post(base + path, files={"file": ("example.wav", audio, "audio/wav")},
                         data=fields, timeout=30)

    response = post("recognize")
    response.raise_for_status()
    result = response.json()
    text = result["text"]
    assert "дуб" in text.lower() and abs(result["duration"] - duration) < 0.01, result
    bad = post("recognize", b"invalid WAV")
    assert bad.status_code == 400 and bad.json()["detail"], bad.text
    print(f"POST /recognize OK ({duration:.2f}s): {text}")

    for path in ("v1/audio/transcriptions", "audio/transcriptions"):
        for fmt, mime in (("json", "application/json"), ("text", "text/plain"),
                          ("verbose_json", "application/json"), ("srt", "application/x-subrip"),
                          ("vtt", "text/vtt")):
            extra = {"timestamp_granularities[]": "segment"} if fmt == "verbose_json" else {}
            response = post(path, model="whisper-1", language="ru", response_format=fmt, **extra)
            response.raise_for_status()
            assert response.headers["Content-Type"].split(";")[0] == mime, (path, fmt, response.headers)
            body = response.content.decode("utf-8")
            if fmt == "json":
                assert response.json()["text"] == text
            elif fmt == "verbose_json":
                data = response.json()
                assert (data["task"], data["language"], data["text"]) == ("transcribe", "ru", text), data
                assert abs(data["duration"] - duration) < 0.01, data
                segment, = data["segments"]
                assert segment["start"] == 0 and abs(segment["end"] - duration) < 0.01 and segment["text"] == text
            elif fmt == "text":
                assert body.strip() == text
            else:
                stamp = "1\n00:00:00,000 --> " if fmt == "srt" else "WEBVTT\n\n00:00:00.000 --> "
                assert body.startswith(stamp) and text in body, body
        aliases = ["default", "gigaam-v3", "gpt-4o-mini-transcribe", "whisper-large-v3-turbo"]
        if not v3_baseline:
            aliases.append("gigaam-v4")
        for model in aliases:
            response = post(path, model=model)
            response.raise_for_status()
            assert response.json()["text"] == text, model
        for fields, audio, param, code in (
            ({}, wav, "model", "missing_field"),
            ({"model": "unknown"}, wav, "model", "unsupported_value"),
            ({"model": "default", "response_format": "unknown"}, wav, "response_format", "invalid_value"),
            ({"model": "default", "response_format": "verbose_json", "timestamp_granularities[]": "word"},
             wav, "timestamp_granularities[]", "unsupported_value"),
            ({"model": "default"}, b"invalid WAV", "file", "invalid_audio"),
        ):
            bad = post(path, audio, **fields)
            assert bad.status_code == 400, (path, fields, bad.text)
            error = bad.json()["error"]
            assert (error["type"], error["param"], error["code"]) == ("invalid_request_error", param, code), error
            assert error["message"]
        print(f"POST /{path} OK (five formats, model aliases and validation errors)")


def check_realtime(base, pcm, model):
    url = base.replace("http", "ws", 1) + "v1/realtime"
    with closing(websocket.create_connection(url, timeout=15)) as ws:
        def send(kind, **fields):
            ws.send(json.dumps({"type": kind, **fields}))

        def receive(kind):
            event = json.loads(ws.recv())
            assert event["type"] == kind and event["event_id"], (kind, event)
            return event

        receive("session.created")
        send("session.update", session={"input_audio_format": "pcm16", "input_sample_rate": 16000,
                                       "input_audio_transcription": {"model": model}})
        assert receive("transcription_session.updated")["session"]["input_audio_transcription"]["model"] == model
        send("unknown.event")
        assert receive("error")["error"]["code"] == "unknown_event_type"
        send("ping")
        send("noop")
        send("input_audio_buffer.clear")
        receive("input_audio_buffer.cleared")
        pcm += bytes(32000)  # One second of silence lets VAD finish the final phrase.
        for offset in range(0, len(pcm), 6400):
            chunk = pcm[offset:offset + 6400]
            if offset == 0:
                send("input_audio_buffer.append", audio=base64.b64encode(chunk).decode("ascii"))
            else:
                ws.send_binary(chunk)
            time.sleep(0.04)
        send("input_audio_buffer.commit")
        events = set()
        finals = []
        for _ in range(80):
            event = json.loads(ws.recv())
            kind = event["type"]
            assert kind != "error", event
            events.add(kind)
            if kind == "conversation.item.input_audio_transcription.completed":
                assert event["item_id"] and event["content_index"] == 0
                finals.append(event["transcript"])
                if "дуб" in " ".join(finals).lower():
                    break
        assert "дуб" in " ".join(finals).lower(), finals
        assert {"input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
                "input_audio_buffer.committed"} <= events, events
    print("WS /v1/realtime OK (session, clear, JSON and binary audio, VAD, commit and transcript)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="e.g. http://127.0.0.1:8081")
    parser.add_argument("--v3-baseline", action="store_true", help="compare against the original v3 Docker image")
    args = parser.parse_args()
    base = args.url.rstrip("/") + "/"
    with requests.Session() as http:
        check_status(http, base, args.v3_baseline)
        wav = check_web(http, base, args.v3_baseline)
        with wave.open(io.BytesIO(wav)) as recording:
            assert (recording.getnchannels(), recording.getsampwidth(), recording.getframerate()) == (1, 2, 16000)
            pcm = recording.readframes(recording.getnframes())
            duration = recording.getnframes() / recording.getframerate()
        check_transcriptions(http, base, wav, duration, args.v3_baseline)
        check_realtime(base, pcm, "default" if args.v3_baseline else "gigaam-v4")
