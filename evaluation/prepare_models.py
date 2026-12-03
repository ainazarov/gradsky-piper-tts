"""Fetch revision-pinned CPU evaluation weights. Run from the project root."""
import argparse
import hashlib
from pathlib import Path

import requests

ASR_REV = "536b0662742c02347bc0e980a01041f333bce120"
SPEAKER_REV = "f0c48c298fd835726c27956a5d617bad7115627e"
ASR_REPO = "Systran/faster-whisper-small"
SPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
SPEAKER_FILE = "voxceleb_resnet34_LM.onnx"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(repo, revision, name, directory, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    row = next(item for item in metadata if item["rfilename"] == name)
    expected = row.get("lfs", {}).get("sha256")
    if path.is_file() and path.stat().st_size == row["size"] and (not expected or sha256(path) == expected):
        return
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1, status_forcelist=(429,500,502,503,504))))
    tmp = path.with_suffix(path.suffix + ".partial")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    with session.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in response.iter_content(2**20):
                out.write(chunk)
    if tmp.stat().st_size != row["size"] or (expected and sha256(tmp) != expected):
        raise ValueError(f"Download integrity check failed for {name}")
    tmp.replace(path)
    print(path, path.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("assets/evaluation"))
    args = parser.parse_args()
    for repo, rev, folder, names in [
        (ASR_REPO, ASR_REV, "whisper-small", ["config.json","tokenizer.json","vocabulary.txt","model.bin"]),
        (SPEAKER_REPO, SPEAKER_REV, "wespeaker", [SPEAKER_FILE]),
    ]:
        response = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}", params={"blobs":"true"}, timeout=30)
        response.raise_for_status()
        for name in names:
            fetch(repo, rev, name, args.directory / folder, response.json()["siblings"])


if __name__ == "__main__":
    main()
