"""Check a user-supplied source against its recorded digest. Never downloads data."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    sources = json.loads((Path(__file__).resolve().parents[1] / "docs/sources.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=sorted(sources))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with args.file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != sources[args.source]["sha256"]:
        raise SystemExit(f"{args.source}: SHA-256 mismatch ({digest})")
    print(f"{args.source}: OK {digest}")


if __name__ == "__main__":
    main()
