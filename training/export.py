"""Export single-speaker Piper VITS from a trusted PyTorch checkpoint (opset 15)."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from piper.train.vits.lightning import VitsModel


class Inference(torch.nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, symbols, lengths, scales):
        return self.generator.infer(
            symbols, lengths,
            noise_scale=scales[0], length_scale=scales[1], noise_scale_w=scales[2]
        )[0]


def export(checkpoint, output):
    torch.manual_seed(112)
    torch.set_num_threads(2)
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    model = VitsModel(mos_metric=None)
    model.load_state_dict(state["state_dict"], strict=True)
    del state
    model.eval()
    model.model_g.dec.remove_weight_norm()
    inference = Inference(model.model_g).eval()
    symbols = torch.randint(1, 64, (1, 32))
    scales = torch.tensor([0.667, 1.0, 0.8])
    output.parent.mkdir(exist_ok=True, parents=True)
    temporary = output.with_suffix(".part.onnx")
    with torch.no_grad():
        torch.onnx.export(
            inference, (symbols, torch.tensor([32]), scales), temporary,
            input_names=["input", "input_lengths", "scales"], output_names=["output"],
            dynamic_axes={"input": {1: "phonemes"}, "output": {2: "samples"}},
            opset_version=15, dynamo=False,
        )
    onnx.checker.check_model(str(temporary))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(temporary), opts, providers=["CPUExecutionProvider"])
    for length in [11, 53]:
        result = sess.run(None, {"input": np.arange(1, length + 1, dtype="int64")[None, :],
                                "input_lengths": np.array([length], dtype="int64"),
                                "scales": scales.numpy()})[0]
        if result.ndim != 3 or result.shape[2] < 256 or not np.isfinite(result).all():
            raise ValueError(f"Invalid ONNX output for {length} phonemes")
    temporary.replace(output)
    print(f"Checked {output} (sha256 {hashlib.sha256(output.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
