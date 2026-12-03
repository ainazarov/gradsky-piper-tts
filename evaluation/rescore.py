"""Re-evaluate the archived audio without regenerating audio or loading Piper weights."""
import argparse
import json
from pathlib import Path

from evaluate import DEFAULT_OUT, Scorer, read_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("teacher_train","base_train","base_test","adapted_train","adapted_test"),
                        required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    arm = read_json(args.out / (args.condition+".json"))
    protocol = arm["protocol"]
    reference = Path(protocol["reference"])
    if sha256(reference) != protocol["reference_sha256"]:
        raise ValueError("Reference audio differs from the archived evaluation")
    scorer = Scorer(Path("assets/evaluation"), reference, protocol["threads"])
    differences = []
    words, errors = 0, 0
    for row in arm["items"]:
        wav = Path(row["wav"])
        if sha256(wav) != row["sha256"]:
            raise ValueError(f"Archived audio changed: {wav}")
        rescored = scorer.score(wav,row["text"])
        words += rescored["words"]
        errors += sum(rescored[k] for k in ("substitutions","deletions","insertions"))
        if rescored["hypothesis_norm"] != row["hypothesis_norm"] or abs(rescored["speaker_cosine"]-row["speaker_cosine"]) > 1e-4:
            differences.append(row["id"])
    print(json.dumps(dict(condition=args.condition,files_checked=len(arm["items"]),words=words,errors=errors,
                          wer=errors/words,items_with_different_scores=differences), indent=2))
    if differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
