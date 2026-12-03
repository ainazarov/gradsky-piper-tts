"""Collect blind, machine-generated listening notes for the demonstration clips."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import scipy.signal
import soundfile as sf
import torch
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from transformers import __version__ as transformers_version

MODEL = "Qwen/Qwen2.5-Omni-3B"
REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
PROMPT = ("Listen to this single clip. Briefly describe the voice you hear, the pacing and any audible "
          "distortions or unnatural sounds. Mention a concrete feature of the sound you heard. "
          "Do not guess the identity of the speaker or how the clip was made. Answer in English in two sentences.")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default=MODEL, help="Pinned Hugging Face model or its downloaded snapshot")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--test-file", type=Path, help="Run the model on just this file and print the note")
    args = p.parse_args()
    torch.set_num_threads(4)
    model_args = dict(revision=REVISION) if args.source == MODEL else {}
    cfg = Qwen2_5OmniConfig.from_pretrained(args.source, **model_args).thinker_config
    proc = Qwen2_5OmniProcessor.from_pretrained(args.source, **model_args)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.source, config=cfg, dtype=torch.float16 if args.device == "cuda" else torch.float32,
        device_map={"": args.device}, attn_implementation="eager", **model_args).eval()
    system = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
              "perceiving auditory and visual inputs, as well as generating text and speech.")
    msg = [{"role": "system", "content": [{"type": "text", "text": system}]},
           {"role": "user", "content": [{"type": "audio", "audio": "clip"}, {"type": "text", "text": PROMPT}]}]
    formatted = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    result = Path("results/evaluation")
    paths = [args.test_file] if args.test_file else [Path("data/reference/evaluation.wav")] + [
        Path(r["wav"]) for r in json.loads((result/"examples/index.json").read_text(encoding="utf-8"))]
    notes = []
    for path in paths:
        wave, sr = sf.read(path, dtype="float32", always_2d=True)
        gcd = math.gcd(sr, 16000)
        wav = scipy.signal.resample_poly(wave.mean(axis=1), 16000//gcd, sr//gcd)
        batch = proc(text=formatted, audio=[wav], sampling_rate=16000, return_tensors="pt",
                     padding=True).to(model.device)
        batch["input_features"] = batch["input_features"].to(model.dtype)
        ids = model.generate(**batch, do_sample=False, max_new_tokens=85,
                             eos_token_id=[proc.tokenizer.eos_token_id,
                                           proc.tokenizer.convert_tokens_to_ids("<|im_end|>")],
                             stop_strings=["\nHuman:", "\nUser:", "\nAssistant:"], tokenizer=proc.tokenizer)
        raw = proc.batch_decode(ids[:, batch.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        note = re.split(r"\n\s*(?:human|user|assistant)\s*:", raw, maxsplit=1, flags=re.I)[0].strip()
        notes.append(dict(wav=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          note=note, raw_generated=raw))
        print(path.name, note, flush=True)
    if not args.test_file:
        metadata = dict(model=MODEL, revision=REVISION, prompt=PROMPT, device=args.device,
                        torch=torch.__version__, transformers=transformers_version, notes=notes)
        (result/"machine_listening.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False)+"\n",
                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
