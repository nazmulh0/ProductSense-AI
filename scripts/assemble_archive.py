"""Split or assemble a private run ZIP with per-part and complete SHA-256 checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def split_archive(source, folder, chunk_size=24 * 1024 * 1024):
    source, folder = Path(source), Path(folder)
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    folder.mkdir(parents=True, exist_ok=True)
    parts, full = [], hashlib.sha256()
    with source.open("rb") as stream:
        while block := stream.read(chunk_size):
            name = f"{source.stem}.part{len(parts)+1:03d}"
            (folder / name).write_bytes(block)
            full.update(block)
            parts.append({"name": name, "bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()})
    manifest = {"archive": source.name, "bytes": source.stat().st_size,
                "sha256": full.hexdigest(), "parts": parts}
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def assemble_archive(manifest_path, output=None):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = manifest["archive"]
    if Path(name).name != name:
        raise ValueError("Invalid archive filename")
    output = Path(output) if output else manifest_path.parent.parent / name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    full, total = hashlib.sha256(), 0
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            seen = set()
            for part in manifest["parts"]:
                name = part["name"]
                if Path(name).name != name or name in seen:
                    raise ValueError("Invalid or duplicate part filename")
                seen.add(name)
                block = (manifest_path.parent / name).read_bytes()
                if len(block) != part["bytes"] or hashlib.sha256(block).hexdigest() != part["sha256"]:
                    raise ValueError(f"Corrupted part: {name}")
                tmp.write(block)
                full.update(block)
                total += len(block)
            if total != manifest["bytes"] or full.hexdigest() != manifest["sha256"]:
                raise ValueError("Complete archive verification failed")
            tmp.close()
            temp_path.rename(output)
        finally:
            temp_path.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Manifest for assembly, or ZIP with --split")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = split_archive(args.path, args.output or Path("private-run-parts")) if args.split else assemble_archive(args.path, args.output)
    print(result)
