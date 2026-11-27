#!/usr/bin/env python3
"""Export the formatted GigaAM-v4 CTC head for the C++ CPU server."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel


MODEL = "ai-sage/GigaAM-v4"
REVISION = "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b"


class WaveformCTC(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.head = model.heads["e2e"].decoder_layers[0]
        mel = model.preprocessor.featurizer[0]
        self.n_fft = mel.n_fft
        self.hop = mel.hop_length
        self.register_buffer("window", mel.spectrogram.window)
        self.register_buffer("mel_filters", mel.mel_scale.fb)
        vocabulary = model.decodings["e2e"].tokenizer.vocab
        self.blank = len(vocabulary)
        # Each label is a character. Zero padding is removed before returning UTF-8.
        encoded = [list(label.encode("utf-8")) for label in vocabulary]
        assert all(label and 0 not in label for label in encoded)
        width = max(map(len, encoded))
        self.register_buffer("utf8", torch.tensor(
            [label + [0] * (width - len(label)) for label in encoded], dtype=torch.uint8
        ))

    def forward(self, waveform):
        # The real/imaginary representation exports as standard ONNX STFT.
        spectrum = torch.stft(waveform, self.n_fft, self.hop, window=self.window,
                              center=False, return_complex=False)
        power = spectrum.square().sum(-1).transpose(1, 2)
        mel = (power @ self.mel_filters).clamp(1e-9, 1e9).log().transpose(1, 2)
        lengths = torch._shape_as_tensor(mel)[2:3]
        encoded, lengths = self.encoder.forward_for_export(mel, lengths)
        labels = self.head(encoded).argmax(1)[0, :lengths[0]]
        changed = torch.cat((torch.ones_like(labels[:1], dtype=torch.bool),
                             labels[1:] != labels[:-1]))
        pieces = self.utf8[labels[changed & (labels != self.blank)]]
        return pieces[pieces != 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="local snapshot of the pinned CTC revision")
    parser.add_argument("--output", type=Path, default=Path("models/gigaam-v4-ctc/ctc.int8.onnx"))
    args = parser.parse_args()
    model = AutoModel.from_pretrained(
        str(args.source) if args.source else MODEL,
        revision=REVISION, trust_remote_code=True, local_files_only=bool(args.source),
    ).eval()
    graph = WaveformCTC(model.model).eval()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        fp32 = Path(tmp) / "ctc.onnx"
        int8 = Path(tmp) / "ctc.int8.onnx"
        with torch.inference_mode(), graph.encoder.onnx_export_mode():
            torch.onnx.export(
                graph, (torch.zeros(1, 16000),), str(fp32), opset_version=17,
                input_names=["waveform"], output_names=["transcript_utf8"],
                dynamic_axes={"waveform": {1: "samples"}, "transcript_utf8": {0: "bytes"}},
                dynamo=False,
            )
        # Only quantize encoder projections. Keep log-mel extraction in float.
        network = onnx.load(fp32, load_external_data=False).graph
        weights = {tensor.name for tensor in network.initializer} - {"mel_filters"}
        projections = [node.name for node in network.node
                       if node.op_type in ("MatMul", "Gemm") and node.input[1] in weights]
        if not projections:
            raise RuntimeError("Could not identify encoder projections in the exported graph")
        quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, nodes_to_quantize=projections,
                         op_types_to_quantize=["MatMul", "Gemm"], extra_options={"MatMulConstBOnly": True})
        os.replace(int8, args.output)


if __name__ == "__main__":
    main()
