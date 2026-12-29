"""Collect completed private Colab downloads, verify and safely import a full run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import zipfile

from scripts.assemble_archive import assemble_archive


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def collect(manifest_path, downloads):
    manifest_path, downloads = Path(manifest_path), Path(downloads)
    manifest = json.loads(manifest_path.read_text())
    verified = 0
    for part in manifest["parts"]:
        name = part["name"]
        if Path(name).name != name:
            raise ValueError("Invalid part filename")
        dest = manifest_path.parent / name
        for source in (dest, downloads / name):
            if source.is_file() and source.stat().st_size == part["bytes"] and sha256(source) == part["sha256"]:
                if source != dest:
                    shutil.copy2(source, dest)
                verified += 1
                break
    return verified, len(manifest["parts"])


def import_archive(archive, root):
    """Do not overwrite existing, differing files; reject unsafe archive entries."""
    root = Path(root).resolve()
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
        for info in z.infolist():
            path = PurePosixPath(info.filename)
            if (path.is_absolute() or ".." in path.parts or stat.S_ISLNK(info.external_attr >> 16) or
                    not (path.parts[:1] == ("artifacts",) or path.parts[:2] == ("data", "processed"))):
                raise ValueError(f"Unexpected private archive entry: {info.filename}")
            dest = root / info.filename
            if not dest.resolve().is_relative_to(root):
                raise ValueError(f"Unsafe destination: {dest}")
            if dest.is_file():
                with z.open(info) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != sha256(dest):
                        raise FileExistsError(f"Existing file differs: {dest}")
        for info in z.infolist():
            if not (root / info.filename).exists():
                z.extract(info, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("private-run-parts/manifest.json"))
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--wait", type=int, default=0, help="Maximum seconds to wait for remaining downloads")
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    previous = None
    while True:
        verified, total = collect(args.manifest, args.downloads)
        if verified != previous:
            print(f"Verified {verified}/{total} parts", flush=True)
            previous = verified
        if verified == total:
            manifest = json.loads(args.manifest.read_text())
            output = args.manifest.parent.parent / manifest["archive"]
            if not output.exists():
                assemble_archive(args.manifest, output)
            if output.stat().st_size != manifest["bytes"] or sha256(output) != manifest["sha256"]:
                raise ValueError("Full archive failed verification")
            import_archive(output, Path.cwd())
            print("PASS: complete private run archive verified and imported", flush=True)
            return
        if time.monotonic() >= deadline:
            print("Waiting for remaining parts; no incomplete ZIP was assembled.", flush=True)
            return
        time.sleep(min(15, max(0, deadline - time.monotonic())))


if __name__ == "__main__":
    main()
