"""Screen all teacher utterances for large text/audio mismatches before training."""
import argparse
import json
import time
from pathlib import Path

from evaluate import Scorer, normalize, read_json, read_rows, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="Score arriving PCM files while manifests are being built")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    out = Path("results/evaluation/teacher_audit")
    out.mkdir(parents=True, exist_ok=True)
    reference = Path("data/reference/evaluation.wav")
    scorer = Scorer(Path("assets/evaluation"), reference, args.threads)
    protocol = dict(reference_sha256=sha256(reference), implementation_sha256=sha256(Path(__file__).with_name("evaluate.py")))
    while True:
        rows = []
        final = True
        for split in ("train", "validation"):
            manifest = Path(f"data/{split}.jsonl")
            original = Path("data/train_unfiltered.jsonl")
            if split == "train" and original.is_file():
                manifest = original
            if manifest.exists():
                rows.extend(read_rows(manifest))
            else:
                if not args.wait:
                    raise FileNotFoundError(manifest)
                final = False
                src = Path(f"data_sources/{split}.txt")
                if not src.exists():
                    continue
                for i,text in enumerate(src.read_text(encoding="utf-8-sig").splitlines(),1):
                    key = f"{split}_{i:04d}"
                    if text.strip():
                        rows.append(dict(id=key,text=text, audio_filepath=f"data/wavs/{key}.wav"))
        audit = []
        for row in rows:
            wav = Path(row["audio_filepath"])
            if not wav.is_file() or wav.stat().st_size < 50:
                if final:
                    raise FileNotFoundError(wav)
                continue
            report = out / (row["id"]+".json")
            item = read_json(report) if report.is_file() else {}
            if (item.get("reference_norm") != normalize(row["text"]) or item.get("sha256") != sha256(wav)
                    or item.get("protocol") != protocol):
                score = scorer.score(wav, row["text"])
                item = dict(id=row["id"],text=row["text"],protocol=protocol,**score)
                write_json(report,item)
                if item["wer"] >= .5 or not item["hypothesis_norm"]:
                    print("REVIEW",json.dumps(item,ensure_ascii=False),flush=True)
            audit.append(item)
        print(f"Scored {len(audit)} / {len(rows)} known prompts",flush=True)
        if final:
            words = sum(r["words"] for r in audit)
            errors = sum(r["substitutions"]+r["deletions"]+r["insertions"] for r in audit)
            write_json(out.parent/"teacher_audit.json", dict(n=len(audit),words=words,errors=errors,wer=errors/words,
                review_ids=[r["id"] for r in audit if r["wer"]>=.5 or not r["hypothesis_norm"]],items=audit))
            break
        time.sleep(8)


if __name__ == "__main__":
    main()
