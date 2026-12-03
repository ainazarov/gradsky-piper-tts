"""Select an adaptation strength on the fixed 16-utterance validation set."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch

from export import export
from selection import measure
from train import BASE_HASH, digest


# Overall interpolation reduces drift on a short corpus. The second family
# preserves more of Irina's duration/flow mapping while retaining the vocoder.
PROFILES = {
    "uniform_50": (0.50, 0.50, 0.50),
    "uniform_70": (0.70, 0.70, 0.70),
    "decoder_100": (0.00, 0.35, 1.00),
    "decoder_75": (0.00, 0.35, 0.75),
    "decoder_50": (0.00, 0.35, 0.50),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def blend(base, candidate, weights):
    duration, flow, decoder = weights
    # The shared text encoder was frozen during training. Preserve the
    # trained posterior encoder and discriminator in the Lightning file.
    state = dict(candidate["state_dict"])
    for key, value in state.items():
        for component, factor in (("dp",duration), ("flow",flow), ("dec",decoder)):
            if key.startswith("model_g."+component+".") and value.is_floating_point():
                state[key] = torch.lerp(base[key], value, factor)
                break
    return {**candidate, "state_dict":state}


def save_voice(base, trained, profile, output, config):
    output.mkdir(exist_ok=True, parents=True)
    checkpoint = output / "voice.ckpt"
    torch.save(blend(base, trained, PROFILES[profile]), checkpoint)
    export(checkpoint, output / "voice.onnx")
    shutil.copyfile(config, output / "voice.onnx.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--trained", required=True, type=Path)
    p.add_argument("--eval-python", default=".eval-env/bin/python")
    p.add_argument("--work", default=Path(".training/calibration"), type=Path)
    p.add_argument("--apply-profile", choices=PROFILES,
                   help="Rebuild a previously selected profile without rerunning the sweep")
    p.add_argument("--output-dir", type=Path, help="New directory for --apply-profile")
    p.add_argument("--config", type=Path, default=Path("models/voice.onnx.json"))
    args = p.parse_args()
    if args.apply_profile and not args.output_dir:
        p.error("--apply-profile requires --output-dir")
    torch.set_num_threads(2)
    if digest(args.base) != BASE_HASH:
        raise ValueError("Irina checkpoint hash mismatch")
    base = torch.load(args.base, map_location="cpu", weights_only=False)["state_dict"]
    trained = torch.load(args.trained, map_location="cpu", weights_only=False)
    if args.apply_profile:
        if args.output_dir.exists():
            raise FileExistsError("Choose a new directory for the rebuilt voice")
        save_voice(base, trained, args.apply_profile, args.output_dir, args.config)
        return
    if args.trained.resolve() == Path("models/voice.ckpt").resolve():
        raise ValueError("Use the untouched checkpoint in .training/selected")
    args.work.mkdir(exist_ok=True, parents=True)
    selected = Path(".training/selection")
    original = read(selected/"adapted_test.json")
    baseline = read(selected/"base_test.json")
    dev_ids = {json.loads(t)["id"] for t in Path("data/validation.jsonl").read_text(encoding="utf8").splitlines()}
    if len(dev_ids) != 16:
        raise ValueError("Unexpected validation split")
    def evaluate(report):
        if {r["id"] for r in report["items"]} != dev_ids or len(report["items"]) != len(dev_ids):
            raise ValueError("Wrong development utterances")
        return measure(report["items"])
    teacher = read(Path("results/selection.json"))["teacher"]
    base_metric = evaluate(baseline)
    similarity_limit = base_metric["mean_cosine"] + max(0.05,(teacher["mean_cosine"]-base_metric["mean_cosine"])/2)
    wer_limit = max(0.25,teacher["wer"]+0.1)
    records = {"trained":evaluate(original)}
    original_hash = digest(args.trained)
    best_name = None
    best_key = None
    for name, weights in PROFILES.items():
        work = args.work / name
        output = work/"voice.onnx"
        save_voice(base, trained, name, work, args.config)
        subprocess.run([args.eval_python, "evaluation/evaluate.py", "adapted", "test",
                        "--heldout", "data/validation.jsonl", "--count", "16", "--threads", "2",
                        "--model", str(output), "--out", str(work)], check=True)
        record = read(work/"adapted_test.json")
        metric = evaluate(record)
        records[name] = dict(weights=list(weights), **metric)
        print(name, metric, flush=True)
        key = (metric["wer"], -metric["mean_cosine"])
        if metric["wer"] <= wer_limit and metric["mean_cosine"] >= similarity_limit:
            if best_key is None or key < best_key:
                best_name, best_key = name, key
    results = Path("results")
    audit = dict(validation="data/validation.jsonl", original_checkpoint_sha256=original_hash,
                 base_sha256=BASE_HASH, order=["duration","flow","decoder"],
                 maximum_wer=wer_limit, minimum_cosine=similarity_limit,
                 criterion="lowest validation WER among passing profiles, then highest speaker cosine",
                 profiles=records, selected=best_name)
    (results/"calibration.json").write_text(json.dumps(audit, indent=2)+"\n")
    if best_name is None:
        raise RuntimeError("No interpolation passed the original validation gate")
    choice = args.work/best_name
    # Commit artifacts only after all candidates have finished validation.
    for name in ("voice.ckpt", "voice.onnx", "voice.onnx.json"):
        shutil.copyfile(choice/name, Path("models")/name)
    # Keep the original validation scores available for a repeat of the sweep.
    shutil.copyfile(selected / "base_test.json", choice / "base_test.json")
    subprocess.run([args.eval_python, "training/selection.py", "--scored", str(choice)], check=True)
    path = results/"training.json"
    info = read(path)
    info.update(unblended_sha256=digest(args.trained), checkpoint_sha256=digest(Path("models/voice.ckpt")),
                calibration=best_name, onnx_sha256=digest(Path("models/voice.onnx")))
    path.write_text(json.dumps(info, indent=2)+"\n")
    path = results/"selection.json"
    choice_record = read(path)
    choice_record["selection"].update(calibration=best_name, metric="minimum validation mel L1 by epoch, then development-set interpolation")
    path.write_text(json.dumps(choice_record, indent=2)+"\n")


if __name__ == "__main__":
    main()
