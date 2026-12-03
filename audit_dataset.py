"""Check correspondence, format, integrity, and acoustic levels of the finished corpus."""
import json

import numpy as np
import soundfile as sf

from prepare_dataset import DATA, ROOT, RATE, read_prompts, sha


def main():
    seen = set()
    retained_wavs = set()
    for split in ('train', 'validation', 'test'):
        manifest = DATA / f'{split}.jsonl'
        rows = [json.loads(line) for line in manifest.read_text(encoding='utf8').splitlines()]
        prompts = {r['id']: r['text'] for r in read_prompts(split)}
        duration = 0
        for row in rows:
            if row['text'] in seen or prompts.get(row['id']) != row['text']:
                raise ValueError(f'Duplicate or mismatched prompt {row["id"]}')
            seen.add(row['text'])
            if split == 'test':
                continue
            path = DATA / 'wavs' / f'{row["id"]}.wav'
            if path.resolve() != (ROOT / row['audio_filepath']).resolve() or sha(path) != row['sha256']:
                raise ValueError(f'Path or checksum mismatch: {path}')
            audio, rate = sf.read(path)
            if sf.info(path).subtype != 'PCM_16' or rate != RATE or audio.ndim != 1:
                raise ValueError(f'Format mismatch: {path}')
            secs = len(audio) / rate
            if (abs(secs-row['duration']) > 1e-5 or not .65 <= secs <= 20 or
                    not np.isfinite(audio).all() or np.abs(audio).max() >= .999 or
                    np.sqrt(np.mean(audio**2)) < .006):
                raise ValueError(f'Quality gate failed: {path}')
            duration += secs
            retained_wavs.add(path)
        print(f'{split}: {len(rows)} verified records, {duration:.2f} seconds')
    if len(rows) < 100:
        raise ValueError('At least 100 distinct held-out prompts are required')
    extra = set((DATA / 'wavs').glob('*.wav')) - retained_wavs
    if extra:
        print(f'{len(extra)} WAVs retained for audit outside the fitting and validation splits')


if __name__ == '__main__':
    main()
