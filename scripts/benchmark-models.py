#!/usr/bin/env python3
"""Compare two running ASR servers on paired samples of two public Russian test sets."""

import argparse
import io
import json
import math
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as parquet
import requests
import soundfile as sf
from rapidfuzz.distance import Levenshtein


def sample_corpus(name, path, count, rng):
    data = parquet.ParquetFile(path)
    indices = set(rng.sample(range(data.metadata.num_rows), count))
    clips = []
    index = 0
    for batch in data.iter_batches(batch_size=64, columns=["text", "audio"]):
        for row in batch.to_pylist():
            if index in indices:
                samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                assert rate == 16000 and samples.ndim == 1 and len(samples) > 0
                wav = io.BytesIO()
                sf.write(wav, samples, rate, format="WAV", subtype="PCM_16")
                clips.append((name, index, row["text"], len(samples) / rate, wav.getvalue()))
            index += 1
    return clips


def recognize(client, url, audio):
    # Let the previous server's ONNX worker threads finish spinning on the shared cores.
    time.sleep(0.05)
    start = time.perf_counter()
    for attempt in range(3):
        response = client.post(url.rstrip("/") + "/recognize",
                               files={"file": ("sample.wav", audio, "audio/wav")}, timeout=60)
        if response.status_code != 503 or attempt == 2:
            break
        time.sleep(0.05)
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    return dict(text=response.json()["text"], seconds=elapsed, retries=attempt)


def words(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"), flags=re.UNICODE)


def summarize(rows, version):
    word_errors = word_count = char_errors = char_count = 0
    times = []
    for row in rows:
        ref, hyp = words(row["reference"]), words(row[version]["text"])
        word_errors += Levenshtein.distance(ref, hyp)
        word_count += len(ref)
        ref_chars, hyp_chars = "".join(ref), "".join(hyp)
        char_errors += Levenshtein.distance(ref_chars, hyp_chars)
        char_count += len(ref_chars)
        times.append(row[version]["seconds"])
    times.sort()
    duration = sum(row["audio_seconds"] for row in rows)
    return dict(clips=len(rows), audio_s=duration, words=word_count, word_errors=word_errors,
                wer=word_errors / word_count, cer=char_errors / char_count, rtf=sum(times) / duration,
                wall_s=sum(times), retries=sum(row[version]["retries"] for row in rows),
                p50_ms=1000 * times[math.ceil(0.50 * len(times)) - 1],
                p95_ms=1000 * times[math.ceil(0.95 * len(times)) - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("librispeech", type=Path)
    parser.add_argument("golos_farfield", type=Path)
    parser.add_argument("--v3", default="http://127.0.0.1:18083")
    parser.add_argument("--v4", default="http://127.0.0.1:18081")
    parser.add_argument("--count", type=int, default=256, help="clips per corpus")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--output", type=Path, required=True, help="new file for per-clip results")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    rng = random.Random(args.seed)
    clips = sample_corpus("Russian LibriSpeech", args.librispeech, args.count, rng)
    clips += sample_corpus("Golos Farfield", args.golos_farfield, args.count, rng)
    rng.shuffle(clips)
    endpoints = [("v3", args.v3), ("v4", args.v4)]
    rows = []
    with requests.Session() as client, args.output.open("x", encoding="utf-8") as out:
        for _, url in endpoints:
            for clip in clips[:3]:
                recognize(client, url, clip[-1])
        for i, (name, index, reference, duration, audio) in enumerate(clips):
            row = dict(corpus=name, index=index, reference=reference, audio_seconds=duration)
            for version, url in (endpoints if i % 2 == 0 else reversed(endpoints)):
                row[version] = recognize(client, url, audio)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
            if len(rows) % 64 == 0:
                out.flush()
    for name in ("Russian LibriSpeech", "Golos Farfield", "All"):
        subset = [row for row in rows if name == "All" or row["corpus"] == name]
        print(json.dumps(dict(corpus=name, **{v: summarize(subset, v) for v, _ in endpoints})))


if __name__ == "__main__":
    main()
