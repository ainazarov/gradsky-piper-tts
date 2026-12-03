"""Build the HW2 corpus from the bundled radio excerpt and original Russian prompts."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import numpy as np
import requests
from scipy.signal import resample_poly
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SOURCES = ROOT / 'data_sources'
RATE = 22050
SEED = 112
OPENVOICE_COMMIT = '74a1d147b17a8c3092dd5430504bd83ef6c7eb23'
OPENVOICE = 'https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/0ca21e94934d02c13c161296791a5a35972d019c/converter/'
SILERO = 'https://huggingface.co/Derur/silero-models/resolve/bd886ce56f4e686b7b7d88c197454f042c5bf556/tts/ru/ru_v4/v4_ru.pt'
SILERO_HASH = '896ab96347d5bd781ab97959d4fd6885620e5aab52405d3445626eb7c1414b00'
CONVERTER_HASH = '9652c27e92b6b2a91632590ac9962ef7ae2b712e5c5b7f4c34ec55ee2b37ab9e'
REF_HASH = 'f116ad14aa18eda46b7f499a37e11ae2063d4ad7ebd5dc95e76cce78f7866741'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path, url, expected=None):
    if not path.exists() or (expected and sha(path) != expected):
        temp = path.with_suffix('.partial')
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with temp.open('wb') as output:
                for block in response.iter_content(2**20):
                    output.write(block)
        if expected and sha(temp) != expected:
            raise ValueError(f'Unexpected hash for {path}')
        temp.replace(path)
    return path


def references():
    original = SOURCES / 'Aleksandr_Gradskij_voice.oga'
    if sha(original) != REF_HASH:
        raise ValueError('Bundled Gradsky excerpt differs from the cited source')
    samples, rate = sf.read(original, always_2d=True, dtype='float32')
    reference = DATA / 'reference'
    reference.mkdir(parents=True, exist_ok=True)
    for name, start, end in [('conditioning', 0, 14), ('evaluation', 16, 28)]:
        audio = samples[rate*start:rate*end].mean(axis=1)
        divisor = np.gcd(rate, RATE)
        audio = resample_poly(audio, RATE//divisor, rate//divisor)
        sf.write(reference / (name + '.wav'), audio, RATE, subtype='PCM_16')


def read_prompts(split):
    rows = []
    for n, line in enumerate((SOURCES / (split + '.txt')).read_text(encoding='utf-8-sig').splitlines(), 1):
        text = unicodedata.normalize('NFC', line)
        text = ' '.join(text.replace('—', ', ').replace('–', ', ').lower().split())
        if not text:
            continue
        if not re.fullmatch(r'[а-яё.,!?\-:; ]+', text):
            raise ValueError(f'Unsupported symbol at {split}:{n}: {text!r}')
        rows.append({'id': f'{split}_{n:04d}', 'text': text})
    if not rows:
        raise ValueError(f'Empty split {split}')
    return rows


def load_teacher(cache):
    cache.mkdir(exist_ok=True, parents=True)
    repo = cache / 'OpenVoice'
    if not repo.exists():
        subprocess.run(['git', 'clone', 'https://github.com/myshell-ai/OpenVoice.git', str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', '--detach', OPENVOICE_COMMIT], check=True)
    rev = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if rev != OPENVOICE_COMMIT:
        raise ValueError(f'Expected OpenVoice {OPENVOICE_COMMIT}, got {rev}')
    sys.path.insert(0, str(repo))
    from openvoice.models import SynthesizerTrn
    config = json.loads(fetch(cache / 'config.json', OPENVOICE + 'config.json').read_text())
    weights = fetch(cache / 'checkpoint.pth', OPENVOICE + 'checkpoint.pth', CONVERTER_HASH)
    converter = SynthesizerTrn(0, 513, n_speakers=0, **config['model']).eval()
    converter.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['model'])
    base_path = fetch(cache / 'silero.pt', SILERO, SILERO_HASH)
    base = torch.package.PackageImporter(str(base_path)).load_pickle('tts_models', 'model')
    base.to(torch.device('cpu'))
    return base, converter


def spectrum(samples, device):
    # Exact OpenVoice v2 magnitude STFT: 384-sample reflection on each side.
    wave = torch.from_numpy(np.asarray(samples, dtype=np.float32)).to(device)[None, :]
    wave = torch.nn.functional.pad(wave.unsqueeze(1), (384, 384), mode='reflect').squeeze(1)
    spec = torch.stft(wave, 1024, hop_length=256, win_length=1024,
                      window=torch.hann_window(1024, device=device), center=False, return_complex=True)
    return torch.sqrt(spec.abs().square() + 1e-6)


def write_manifest(split, rows):
    path = DATA / (split + '.jsonl')
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    if split != 'test':
        (DATA / (split + '.csv')).write_text(''.join(f"{r['id']}|{r['text']}\n" for r in rows), encoding='utf-8')


def finish_audio(samples):
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < .01:
        raise ValueError('Converter produced a silent or non-finite waveform')
    # Keep 90 ms at both edges of the active region, retain internal pauses.
    frame = 220
    frames = np.array_split(samples[:len(samples)//frame*frame], len(samples)//frame)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    active = np.flatnonzero(rms > max(.0015, rms.max()*.015))
    if not len(active):
        raise ValueError('Empty active region')
    output = samples[max(0,(active[0]-9)*frame):min(len(samples),(active[-1]+10)*frame)].copy()
    output -= output.mean()
    output *= min(4., .89/(np.max(np.abs(output)) + 1e-8))
    return output


@torch.inference_mode()
def run(args):
    references()
    if args.references_only:
        return
    if args.only_test:
        write_manifest('test', read_prompts('test'))
        return
    torch.set_num_threads(args.threads)
    base, converter = load_teacher(args.cache)
    converter.to(args.device)
    torch.manual_seed(SEED)
    prompt, _ = sf.read(DATA / 'reference/conditioning.wav', dtype='float32')
    # Average two disjoint seven-second embeddings of the authentic radio clip.
    target = torch.stack([converter.ref_enc(spectrum(a, args.device).transpose(1,2)).unsqueeze(-1)
                          for a in np.array_split(prompt, 2)]).mean(0)
    (DATA / 'wavs').mkdir(exist_ok=True)
    all_texts = set()
    for split in args.splits:
        rows = read_prompts(split)
        for n, row in enumerate(rows):
            if row['text'] in all_texts:
                raise ValueError(f"Repeated transcript: {row['text']}")
            all_texts.add(row['text'])
            if split == 'test':
                continue
            uid = row['id']
            torch.manual_seed(SEED + n + (100000 if split == 'validation' else 0))
            content = base.apply_tts(text=row['text'], speaker='aidar', sample_rate=24000,
                                     put_accent=True, put_yo=True).detach().cpu().numpy()
            spec = spectrum(resample_poly(content, 147, 160), args.device)
            source = converter.ref_enc(spec.transpose(1,2)).unsqueeze(-1)
            lengths = torch.tensor([spec.shape[-1]], device=args.device)
            output = converter.voice_conversion(spec, lengths, source, target, tau=.3)[0][0,0].cpu().numpy()
            output = finish_audio(output)
            path = DATA / 'wavs' / (uid + '.wav')
            sf.write(path.with_suffix('.tmp'), output, RATE, format='WAV', subtype='PCM_16')
            path.with_suffix('.tmp').replace(path)
            audio, rate = sf.read(path)
            seconds = len(audio) / rate
            rms = float(np.sqrt(np.mean(audio**2)))
            if rate != RATE or audio.ndim != 1 or not 0.65 <= seconds <= 20 or rms < .006 or max(abs(audio)) >= .999:
                raise ValueError(f'Audio quality gate failed for {uid}')
            row.update(audio_filepath=path.relative_to(ROOT).as_posix(), duration=round(seconds,5),
                       rms=round(rms,6), peak=round(float(max(abs(audio))),6), sha256=sha(path))
            if (n+1) % 10 == 0 or n == 0:
                print(f'{split} {n+1}/{len(rows)}', flush=True)
        write_manifest(split, rows)
    if set(args.splits) == {'train', 'validation', 'test'}:
        summary = {}
        for split in ('train', 'validation'):
            saved = [json.loads(line) for line in (DATA / f'{split}.jsonl').read_text(encoding='utf8').splitlines()]
            durations = [r['duration'] for r in saved]
            summary[split] = dict(count=len(saved), seconds=round(sum(durations), 4),
                                  min_seconds=min(durations), max_seconds=max(durations),
                                  min_rms=min(r['rms'] for r in saved), max_peak=max(r['peak'] for r in saved))
        summary['test'] = {'text_count': len(read_prompts('test'))}
        summary['environment'] = dict(python=sys.version, cuda=torch.version.cuda,
                                      gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
                                      packages={p:version(p) for p in
                                                ('torch','numpy','scipy','soundfile','requests','omegaconf')})
        (DATA/'audit.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path.home()/'.cache'/'hw2teacher')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    p.add_argument('--splits', nargs='+', choices=['train','validation','test'], default=['train','validation','test'])
    p.add_argument('--references-only', action='store_true')
    p.add_argument('--only-test', action='store_true')
    run(p.parse_args())
