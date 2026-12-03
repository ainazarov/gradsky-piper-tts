"""Aggregate the five completed arms and select three contrasting held-out WAVs."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from evaluate import DEFAULT_OUT, SEED, read_json, write_json
from prepare_models import sha256


def summarize(rows):
    words = sum(r["words"] for r in rows)
    errors = {k: sum(r[k] for r in rows) for k in ("insertions", "deletions", "substitutions")}
    cosine = [r["speaker_cosine"] for r in rows]
    return dict(n=len(rows), words=words, **errors, wer=sum(errors.values()) / words,
                speaker_cosine_mean=float(np.mean(cosine)), speaker_cosine_median=float(np.median(cosine)),
                exact_utterances=sum(r["wer"] == 0 for r in rows))


def paired_delta(adapted, other):
    if [(r["id"],r["text"]) for r in adapted] != [(r["id"],r["text"]) for r in other]:
        raise ValueError("Mismatched prompts in paired comparison")
    cosine_delta = np.asarray([a["speaker_cosine"] - b["speaker_cosine"] for a, b in zip(adapted, other)])
    def errors(row):
        return row["insertions"] + row["deletions"] + row["substitutions"]
    err_delta = np.asarray([errors(a)-errors(b) for a, b in zip(adapted, other)])
    words = np.asarray([r["words"] for r in adapted])
    idx = np.random.default_rng(SEED).integers(len(adapted), size=(2000,len(adapted)))
    return dict(wer_delta=float(err_delta.sum()/words.sum()),
                wer_delta_ci95=np.quantile(err_delta[idx].sum(axis=1)/words[idx].sum(axis=1), [.025,.975]).tolist(),
                speaker_cosine_delta=float(cosine_delta.mean()),
                speaker_cosine_delta_ci95=np.quantile(cosine_delta[idx].mean(axis=1), [.025,.975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    arms = {}
    protocols = {}
    for name in ["teacher_train", "base_train", "adapted_train", "base_test", "adapted_test"]:
        document = read_json(args.out / (name + ".json"))
        rows = document["items"]
        if len(rows) != 100 or len(set(r["id"] for r in rows)) != len(rows):
            raise ValueError(f"Expected 100 distinct utterances in {name}")
        for row in rows:
            if sha256(Path(row["wav"])) != row["sha256"]:
                raise ValueError(f"Audio changed after scoring {name}/{row['id']}")
        if name != "teacher_train":
            target = args.out / "audio" / name
            target.mkdir(parents=True, exist_ok=True)
            for item in rows:
                source = Path(item["wav"])
                wav = target / (item["id"]+".wav")
                if source.resolve() != wav.resolve():
                    shutil.copyfile(source, wav)
                item["wav"] = wav.as_posix()
            write_json(args.out / (name + ".json"), document)
        arms[name], protocols[name] = rows, document["protocol"]
    protocol_keys = ("asr_revision","asr_precision","asr_beam_size","encoder_revision","reference_sha256")
    for key in protocol_keys:
        if len({p[key] for p in protocols.values()}) != 1:
            raise ValueError("Conditions were scored with different " + key)
    for voice in ("base","adapted"):
        for key in ("model_sha256", "config_sha256"):
            if protocols[voice+"_train"][key] != protocols[voice+"_test"][key]:
                raise ValueError(f"{voice} {key} changed between splits")
    summary = {name:summarize(rows) for name,rows in arms.items()}
    comparisons = {f"adapted_minus_{other}_{split}":paired_delta(arms["adapted_"+split], arms[other+"_"+split])
                   for split,other in (("train","teacher"), ("train","base"), ("test","base"))}
    ordered = sorted(arms["adapted_test"], key=lambda r:(r["wer"], -r["speaker_cosine"], r["id"]))
    selected = {"best":ordered[0], "median":ordered[len(ordered)//2], "hardest":ordered[-1]}
    examples = []
    for label, row in selected.items():
        for arm in ("adapted_test","base_test"):
            item = next(r for r in arms[arm] if r["id"] == row["id"])
            wav = args.out / "examples" / f"{label}_{arm}_{item['id']}.wav"
            wav.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(item["wav"],wav)
            examples.append({**item,"selection":label,"wav":wav.as_posix()})
    write_json(args.out/"examples"/"index.json", examples)
    with (args.out/"items.jsonl").open("w",encoding="utf8") as f:
        for rows in arms.values():
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    write_json(args.out/"summary.json", dict(conditions=summary, comparisons=comparisons,
               protocol=protocols, bootstrap_resamples=2000, bootstrap_seed=SEED))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
