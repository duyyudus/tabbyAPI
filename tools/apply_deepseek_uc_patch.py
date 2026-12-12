"""Reproduce the tested DeepSeek V4.1 Flash 1017 hybrid from the standard EXL3 pack.

Stop inference and keep a backup before using --apply. The default is a read-only check.
The patch directory must contain manifest.json and patch.safetensors from the original
bundle. Allow 5 GiB of free space. If interrupted, rerun the same command before loading
the model. Each verified file is replaced separately.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

DEFAULT_PATCH_DIR = Path(__file__).resolve().parents[1] / "DeepSeek-V4.1-Flash-1017-UC-Patch"
MANIFEST_SHA256 = "0baa803c78758b39e338a5dd73f14d75683d469d119e4a37cff980e49447d5a5"
CHUNK = 8 << 20


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def header(stream):
    length = int.from_bytes(stream.read(8), "little")
    return json.loads(stream.read(length)), stream.tell()


def rebuild(source, output, patch, replacements, start):
    with source.open("rb") as original:
        tensors, base = header(original)
        result = {}
        spans = []
        size = 0
        for key in sorted(tensors, key=lambda k: tensors[k]["data_offsets"][0]):
            if key in replacements:
                stream, offset, tensor = patch, start, replacements[key]
            else:
                stream, offset, tensor = original, base, tensors[key]
            a, b = tensor["data_offsets"]
            length = b - a
            result[key] = dict(tensor, data_offsets=[size, size + length])
            size += length
            if spans and stream is spans[-1][0] and spans[-1][1] + spans[-1][2] == offset + a:
                spans[-1][2] += length
            else:
                spans.append([stream, offset + a, length])

        raw = json.dumps(result, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        output.write(len(raw).to_bytes(8, "little") + raw)
        for stream, offset, remaining in spans:
            stream.seek(offset)
            while remaining:
                block = stream.read(min(remaining, CHUNK))
                if not block:
                    raise EOFError(f"Unexpected end of {stream.name}")
                output.write(block)
                remaining -= len(block)


def replace_file(path, expected, manifest, patch, tensors, start):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".uc-patch-") as tmp:
        candidate = Path(tmp) / path.name
        with candidate.open("xb") as out:
            if path.suffix == ".safetensors":
                rebuild(path, out, patch, tensors, start)
            else:
                data = json.loads(path.read_bytes())
                if path.name == "quantization_config.json":
                    data["tensor_storage"].update(manifest["modules"])
                else:
                    data["metadata"]["total_size"] = manifest["total_size"]
                out.write((json.dumps(data, indent=2) + "\n").encode())
            out.flush()
            os.fsync(out.fileno())
        if sha256(candidate) != expected:
            raise SystemExit(f"Output checksum mismatch for {path.name}. File not replaced.")
        shutil.copymode(path, candidate)
        os.replace(candidate, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Standard model directory")
    parser.add_argument(
        "--apply", action="store_true", help="Replace files in place after checking"
    )
    parser.add_argument(
        "--patch-dir",
        type=Path,
        default=DEFAULT_PATCH_DIR,
        help="Directory containing the patch bundle (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    manifest_path = args.patch_dir / "manifest.json"
    patch_path = args.patch_dir / "patch.safetensors"
    for path in (manifest_path, patch_path):
        if not path.is_file():
            parser.error(f"Missing {path}. Supply the patch bundle with --patch-dir.")
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise SystemExit("Manifest checksum mismatch.")
    manifest = json.loads(raw)
    if sha256(patch_path) != manifest["patch_sha256"]:
        raise SystemExit("Patch checksum mismatch.")

    pending = []
    files = manifest["files"]
    for number, (name, (before, after)) in enumerate(files.items(), 1):
        path = args.model / name
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"Expected a regular file at {path}")
        print(f"Checking {number}/{len(files)}  {name}", flush=True)
        current = sha256(path)
        if current == before:
            pending.append((path, after))
        elif current != after:
            raise SystemExit(f"Unknown checksum for {name}. No changes made this run.")
    if not pending:
        print(f"All {len(files)} target files match the tested hybrid.")
        return
    if not args.apply:
        print(f"{len(pending)} files need patching. No changes made. Use --apply to patch.")
        return
    if shutil.disk_usage(args.model).free < max(p.stat().st_size for p, _ in pending):
        raise SystemExit("Insufficient free space for one temporary file.")
    with patch_path.open("rb") as patch:
        tensors, start = header(patch)
        for number, (path, after) in enumerate(pending, 1):
            print(f"Rebuilding {number}/{len(pending)}  {path.name}", flush=True)
            replace_file(path, after, manifest, patch, tensors, start)
    print(f"Success. All {len(files)} target files match the tested hybrid.")


if __name__ == "__main__":
    main()
