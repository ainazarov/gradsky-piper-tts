"""Praat voiced F0 on the original excerpts and all scored WAVs."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth

from evaluate import DEFAULT_OUT, write_json


def measure(wav):
    contour = parselmouth.Sound(str(wav)).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=450)
    f0 = contour.selected_array["frequency"]
    voiced = f0[f0 > 0]
    return dict(median_hz=float(np.median(voiced)) if len(voiced) else None,
                voiced_frames=len(voiced), total_frames=len(f0))


def main():
    rows = [json.loads(line) for line in (DEFAULT_OUT / "items.jsonl").read_text(encoding="utf8").splitlines()]
    by_arm = defaultdict(list)
    observations = []
    for row in rows:
        name = row["condition"]+"_"+row["split"]
        stats = measure(row["wav"])
        observations.append(dict(condition=name, id=row["id"], **stats))
        if stats["median_hz"] is not None:
            by_arm[name].append(stats["median_hz"])
    summary = {name: dict(n=len(values), median_hz=float(np.median(values)),
                          quartiles_hz=np.quantile(values,[.25,.75]).tolist()) for name,values in by_arm.items()}
    references = {r:measure(Path("data/reference") / (r+".wav")) for r in ("conditioning","evaluation")}
    write_json(DEFAULT_OUT/"pitch.json", dict(parselmouth=parselmouth.VERSION, praat=parselmouth.PRAAT_VERSION,
               pitch_floor_hz=60, pitch_ceiling_hz=450, step_s=.01, references=references,
               conditions=summary, items=observations))


if __name__ == "__main__":
    main()
