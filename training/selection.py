"""Measure speaker adaptation on the 16 development texts before final testing."""
import argparse
import json
from pathlib import Path


def measure(rows):
    words = sum(r["words"] for r in rows)
    errors = sum(r[k] for r in rows for k in ("substitutions", "deletions", "insertions"))
    return dict(utterances=len(rows), words=words, errors=errors, wer=errors/words,
                mean_cosine=sum(r["speaker_cosine"] for r in rows)/len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, default=Path(".training/selection"))
    args = parser.parse_args()
    dev = {json.loads(line)["id"] for line in Path("data/validation.jsonl").read_text(encoding="utf8").splitlines()}
    data = {}
    for condition in ("base", "adapted"):
        record = json.loads((args.scored/f"{condition}_test.json").read_text(encoding="utf8"))
        if {r["id"] for r in record["items"]} != dev or len(record["items"]) != len(dev):
            raise ValueError("The development utterance IDs differ")
        data[condition] = measure(record["items"])
        data[condition]["model_sha256"] = record["protocol"]["model_sha256"]
    audit = json.loads(Path("results/evaluation/teacher_audit.json").read_text(encoding="utf8"))
    rows = [r for r in audit["items"] if r["id"] in dev]
    if {r["id"] for r in rows} != dev:
        raise ValueError("The teacher audit does not cover this development set")
    data["teacher"] = measure(rows)
    # Fixed dev-only gate: close at least half the initial speaker gap and keep
    # word errors below 25% (or within 10 percentage points of the teacher).
    base, teacher, adapted = (data[k] for k in ("base", "teacher", "adapted"))
    sim_target = base["mean_cosine"] + max(0.05, (teacher["mean_cosine"]-base["mean_cosine"])*0.5)
    wer_limit = max(0.25, teacher["wer"]+0.10)
    accepted = adapted["mean_cosine"] >= sim_target and adapted["wer"] <= wer_limit
    data["selection"] = dict(split="data/validation.jsonl", ids=sorted(dev),
                             minimum_cosine=sim_target, maximum_wer=wer_limit,
                             accepted=accepted, metric="minimum validation mel-L1 among training epochs")
    Path("results/selection.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    print(json.dumps(data, indent=2))
    if not accepted:
        raise SystemExit("Development gate missed; inspect the checkpoint before final test")


if __name__ == "__main__":
    main()
