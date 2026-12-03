"""Score a frozen voice with Whisper-small and WeSpeaker ResNet34-LM.

Run from the proj2 root. Each condition writes one JSON file only after all
requested utterances have been scored. Per-WAV measurements survive interrupts.
See evaluation/README.md for the complete commands and interpretation.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import wave
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
from faster_whisper import WhisperModel
from piper import PiperVoice
from piper.config import PiperConfig
from rapidfuzz.distance import Levenshtein
from scipy.signal import resample_poly

from prepare_models import ASR_REPO, ASR_REV, SPEAKER_FILE, SPEAKER_REPO, SPEAKER_REV, sha256

SEED = 112
DEFAULT_OUT = Path("results/evaluation")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def normalize(text):
    # Preserve digits and letters. Punctuation (including hyphens) separates words.
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"), flags=re.UNICODE))


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty manifest or repeated IDs in {path}")
    return rows


def select(args):
    train, heldout = read_rows(args.train), read_rows(args.heldout)
    if args.split == "train":
        train_ids = {Path(s).stem for s in read_json(args.splits)["train"]}
        train = [r for r in train if r["id"] in train_ids]
    if {normalize(r["text"]) for r in train} & {normalize(r["text"]) for r in heldout}:
        raise ValueError("The training and test prompts overlap")
    rows = train if args.split == "train" else heldout
    if len({normalize(r["text"]) for r in rows}) != len(rows) or len(rows) < args.count:
        raise ValueError(f"Need {args.count} distinct prompts in {args.split}, got {len(rows)}")
    rows = random.Random(SEED).sample(sorted(rows, key=lambda r: r["id"]), args.count)
    return sorted(rows, key=lambda r: r["id"])


def session(model, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def audio16k(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    gcd = math.gcd(sr, 16000)
    wave16k = resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)
    if not len(wave16k) or not np.isfinite(wave16k).all():
        raise ValueError(f"Invalid samples in {path}")
    return wave16k


class Scorer:
    def __init__(self, assets, reference, threads):
        self.encoder = session(assets / "wespeaker" / SPEAKER_FILE, threads)
        self.asr = WhisperModel(str(assets / "whisper-small"), device="cpu", compute_type="int8", cpu_threads=threads)
        self.reference = self.embed(audio16k(reference))

    def embed(self, audio):
        opts = knf.FbankOptions()
        opts.mel_opts.num_bins = 80
        opts.frame_opts.dither = 0.0
        opts.frame_opts.window_type = "hamming"
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(16000, (audio * 32768).tolist())
        fbank.input_finished()
        feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        feats -= feats.mean(axis=0)
        out, = self.encoder.run(None, {self.encoder.get_inputs()[0].name: feats[None]})
        vector = out.flatten()
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def score(self, wav, prompt):
        audio = audio16k(wav)
        segments, _ = self.asr.transcribe(audio, language="ru", task="transcribe", beam_size=3,
                                          temperature=0, condition_on_previous_text=False, vad_filter=False)
        hypothesis = " ".join(s.text.strip() for s in segments).strip()
        reference_words = normalize(prompt).split()
        hypothesis_words = normalize(hypothesis).split()
        if not reference_words:
            raise ValueError(f"Empty reference text after normalization: {prompt!r}")
        edits = Counter(op.tag for op in Levenshtein.editops(reference_words, hypothesis_words))
        return dict(hypothesis=hypothesis, reference_norm=" ".join(reference_words),
                    hypothesis_norm=" ".join(hypothesis_words), words=len(reference_words),
                    substitutions=edits["replace"], insertions=edits["insert"], deletions=edits["delete"],
                    wer=sum(edits.values()) / len(reference_words),
                    speaker_cosine=float(np.dot(self.embed(audio), self.reference)),
                    seconds=len(audio) / 16000, sha256=sha256(wav))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("teacher", "adapted", "base"))
    parser.add_argument("split", choices=("train", "test"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--heldout", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--splits", type=Path, default=Path("results/splits.json"))
    parser.add_argument("--reference", type=Path, default=Path("data/reference/evaluation.wav"))
    parser.add_argument("--assets", type=Path, default=Path("assets/evaluation"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.condition == "teacher" and args.split != "train":
        parser.error("Teacher WAVs are supplied for the training pool")
    rows = select(args)
    scorer = Scorer(args.assets, args.reference, args.threads)
    versions = {p: version(p) for p in ("faster-whisper", "ctranslate2", "onnxruntime",
                "kaldi-native-fbank", "piper-tts", "rapidfuzz", "scipy", "soundfile", "numpy")}
    info = dict(asr=ASR_REPO, asr_revision=ASR_REV, asr_precision="int8", asr_beam_size=3,
                encoder=SPEAKER_REPO, encoder_revision=SPEAKER_REV,
                reference=str(args.reference), reference_sha256=sha256(args.reference), versions=versions,
                seed=SEED, threads=args.threads, implementation_sha256=sha256(Path(__file__)))
    voice = None
    if args.condition != "teacher":
        model = args.model or Path("models") / ("voice.onnx" if args.condition == "adapted" else "base.onnx")
        config = Path(str(model) + ".json")
        info.update(model=str(model), model_sha256=sha256(model), config_sha256=sha256(config))
        ort.set_seed(SEED)
        voice = PiperVoice(session=session(model, args.threads), config=PiperConfig.from_dict(read_json(config)))
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    cache = args.out / ".work" / f"{args.condition}_{args.split}_{key}"
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(rows, 1):
        item_id, text = row["id"], row["text"]
        if not re.fullmatch(r"[\w-]+", item_id):
            raise ValueError(f"Invalid utterance identifier: {item_id}")
        wav = cache / f"{item_id}.wav" if voice else Path(row["audio_filepath"])
        record_file = cache / f"{item_id}.json"
        record = read_json(record_file) if record_file.exists() else {}
        if record.get("text") != text or not wav.exists() or record.get("sha256") != sha256(wav):
            if voice:
                tmp = wav.with_suffix(".partial.wav")
                with wave.open(os.fspath(tmp), "wb") as stream:
                    voice.synthesize_wav(text, stream)
                tmp.replace(wav)
            record = dict(id=item_id, text=text, condition=args.condition, split=args.split, wav=wav.as_posix(),
                          **scorer.score(wav, text))
            write_json(record_file, record)
        records.append(record)
        if i % 10 == 0 or i == len(rows):
            print(f"{args.condition}/{args.split}: {i}/{len(rows)}", flush=True)
    write_json(args.out / f"{args.condition}_{args.split}.json", {"protocol":info, "items":records})


if __name__ == "__main__":
    main()
