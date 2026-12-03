"""Apply the documented teacher-ASR screen to the training manifest (idempotent)."""
import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
EXCLUDED = {'train_0178','train_0225','train_0301'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, help='Assert that the saved ASR audit selects these same IDs')
    args = parser.parse_args()
    data = ROOT / 'data'
    current = data / 'train.jsonl'
    original = data / 'train_unfiltered.jsonl'
    rows = [json.loads(line) for line in current.read_text(encoding='utf8').splitlines()]
    ids = {r['id'] for r in rows}
    if len(ids) == 320 and EXCLUDED <= ids:
        shutil.copyfile(current, original)
    rows = [json.loads(line) for line in original.read_text(encoding='utf8').splitlines()]
    if len(rows) != 320 or len({r['id'] for r in rows}) != 320 or not EXCLUDED <= {r['id'] for r in rows}:
        raise ValueError('Unexpected source manifest')
    if args.audit:
        audit = json.loads(args.audit.read_text(encoding='utf8'))['items']
        by_id = {r['id']: r for r in audit}
        if len(by_id) != 336 or any(by_id[r['id']]['sha256'] != r['sha256'] for r in rows):
            raise ValueError('Missing or inconsistent ASR results')
        flagged = {r['id'] for r in audit if r['id'].startswith('train_') and r['wer'] > .75}
        if flagged != EXCLUDED:
            raise ValueError(f'This audit selected different IDs: {flagged}')
    keep = [r for r in rows if r['id'] not in EXCLUDED]
    # Both files are rebuilt from the same frozen source, preserving its ordering.
    for path, text in ((current, ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in keep)),
                       (data/'train.csv', ''.join(f"{r['id']}|{r['text']}\n" for r in keep))):
        temp = path.with_suffix('.tmp')
        temp.write_bytes(text.encode('utf8'))
        temp.replace(path)
    print(f"Kept {len(keep)}/{len(rows)} training utterances ({sum(r['duration'] for r in keep):.2f} s)")


if __name__ == '__main__':
    main()
