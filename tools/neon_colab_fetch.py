"""Resume a chunked Colab checkpoint download using a local sha256sum manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import subprocess


def parts(manifest):
    rows = []
    for line in manifest.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (part-[a-z]{2})", line)
        i = len(rows)
        if not match or match[2] != f"part-{chr(97+i//26)}{chr(97+i%26)}":
            raise ValueError("invalid or nonsequential checkpoint manifest")
        rows.append(match.groups())
    if not rows:
        raise ValueError("empty checkpoint manifest")
    return rows


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def fetch(directory, session, remote, row):
    digest, name = row
    dest = directory / name
    if valid(dest, digest):
        return
    tmp = dest.with_suffix(".partial")
    for _ in range(4):
        try:
            subprocess.run(["colab", "download", "-s", session, remote.rstrip("/") + "/" + name,
                            str(tmp)], timeout=100, check=True, capture_output=True)
        except subprocess.SubprocessError:
            continue
        if valid(tmp, digest):
            tmp.replace(dest)
            print("verified", name, flush=True)
            return
    raise RuntimeError(f"could not verify {name}, rerun to resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("remote")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = parts((args.directory / "manifest").read_text())
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda row: fetch(args.directory, args.session, args.remote, row), rows))
    print(f"Verified {len(rows)} parts")


if __name__ == "__main__":
    main()
