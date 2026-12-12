import json

import pytest

from tools import apply_deepseek_uc_patch as patch


def shard(value):
    header = {"weight": {"dtype": "U8", "shape": [len(value)], "data_offsets": [0, len(value)]}}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + value


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    target = model / "model.safetensors"
    target.write_bytes(shard(b"standard"))
    donor = tmp_path / "patch.safetensors"
    donor.write_bytes(shard(b"uc"))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "patch_sha256": patch.sha256(donor),
                "files": {target.name: [patch.sha256(target), patch.sha256(donor)]},
            }
        )
    )
    monkeypatch.setattr(patch, "MANIFEST_SHA256", patch.sha256(manifest))
    return target, ["--model", str(model), "--patch-dir", str(tmp_path)]


def test_check_apply_and_resume(bundle):
    target, args = bundle
    patch.main(args)
    assert target.read_bytes() == shard(b"standard")
    patch.main([*args, "--apply"])
    assert target.read_bytes() == shard(b"uc")
    patched = target.stat()
    patch.main([*args, "--apply"])
    assert target.stat().st_ino == patched.st_ino


@pytest.mark.parametrize(
    "filename", ["manifest.json", "patch.safetensors", "model/model.safetensors"]
)
def test_rejects_changed_files_before_writing(bundle, tmp_path, filename):
    target, args = bundle
    (tmp_path / filename).write_bytes(b"changed")
    original = target.read_bytes()
    with pytest.raises(SystemExit, match="checksum"):
        patch.main([*args, "--apply"])
    assert target.read_bytes() == original
