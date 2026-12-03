"""Predict NISQA-TTS v1 naturalness for listening examples and the real radio reference.

Use a separate Python 3.11 environment with torch==2.5.1, librosa==0.9.2,
numpy==1.26.4, numba==0.61.2, resampy==0.4.3, pandas, scipy, matplotlib,
pyyaml, soundfile and tqdm. Run from the proj2 directory after summarize.py.
"""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

REVISION = 'fe84f0f252abec382b24367d5b22498a7ce34dbb'
WEIGHTS = 'c556a954cd9536360b4fe6f524ad432816509cd22f436f345b281a7851360656'
URL = 'https://github.com/gabrielmittag/NISQA'


def score(items, repo):
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', URL, str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', REVISION], check=True)
    actual_rev = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    weights = repo/'weights'/'nisqa_tts.tar'
    if actual_rev != REVISION or hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError('NISQA checkout or weights differ from the recorded version')
    sys.path.insert(0, str(repo.resolve()))
    from nisqa.NISQA_model import nisqaModel
    torch.set_num_threads(2)
    with TemporaryDirectory() as temp:
        table = Path(temp)/'inputs.csv'
        with table.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['clip'])
            for item in items:
                writer.writerow([str(Path(item['wav']).resolve())])
        args = dict(mode='predict_csv', pretrained_model=str(weights.resolve()), data_dir='',
                    csv_file=str(table), csv_deg='clip', tr_bs_val=1, tr_num_workers=0,
                    output_dir=None, tr_device='cpu', tr_parallel=False, ms_channel=None)
        results = nisqaModel(args).predict()
    by_filename = dict(zip(results['clip'], results['mos_pred']))
    for item in items:
        wav = Path(item['wav'])
        pred = float(by_filename[str(wav.resolve())])
        if not math.isfinite(pred):
            raise ArithmeticError(f'Non-finite NISQA estimate: {wav}')
        item.update(naturalness_prediction=pred, sha256=hashlib.sha256(wav.read_bytes()).hexdigest())
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.home()/'.cache'/'hw2-nisqa')
    parser.add_argument('--index', type=Path, default=Path('results/evaluation/examples/index.json'))
    parser.add_argument('--output', type=Path, default=Path('results/evaluation/perceptual.json'))
    args = parser.parse_args()
    examples = json.loads(args.index.read_text(encoding='utf-8'))
    items = [{k: r[k] for k in ['id', 'condition', 'selection', 'wav']} for r in examples]
    if {(r['selection'],r['condition']) for r in items} != {(s,c) for s in ('best','median','hardest') for c in ('base','adapted')} or len(items)!=6:
        raise ValueError('Expected three paired baseline and adapted examples')
    items.append(dict(id='evaluation', condition='authentic_radio', selection='reference',
                      wav='data/reference/evaluation.wav'))
    out = dict(method='NISQA-TTS v1.0', quantity='machine-predicted naturalness (MOS scale)',
               source=f'{URL}/tree/{REVISION}', weights_sha256=WEIGHTS, device='cpu',
               selection='Three ASR-ranked held-out pairs and one real same-session radio reference.',
               limitations='Predicted ratings only. The selected examples are not a random evaluation sample. The authentic recording is outside the synthesized-speech target domain.',
               packages={p:version(p) for p in ('torch','numpy','pandas','scipy','librosa','numba','resampy','soundfile','matplotlib')},
               items=score(items,args.repo))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
