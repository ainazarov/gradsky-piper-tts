"""Verify the HW2 hand-in against the supplied SHA-256 list. Requires Python 3.11+."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile


def check(entries, open_entry):
    for entry in entries:
        digest, name = entry.split("  ", 1)
        with open_entry(name) as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    print(f"Verified {len(entries)} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Check a ZIP directly")
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as z:
            entries = z.read("proj2/SHA256SUMS.txt").decode("utf8").splitlines()
            check(entries, lambda name: z.open("proj2/" + name))
    else:
        root = Path(__file__).resolve().parent
        entries = (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
        check(entries, lambda name: (root / name).open("rb"))


if __name__ == "__main__":
    main()
