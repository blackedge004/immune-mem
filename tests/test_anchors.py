"""Tests for disk-verified SHA-256 evidence anchors and Windows/POSIX path defenses."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from immune_mem.anchors import (
    compute_anchor,
    verify_anchor,
    verify_anchors_batch,
)
from immune_mem.models import (
    AnchorRecord,
    AnchorSecurityError,
    AnchorSpec,
    AnchorStatus,
    ValidationError,
)


def _make_record(
    rel_path: str,
    sha256: str,
    line_start: int | None = None,
    line_end: int | None = None,
    byte_size: int = 0,
) -> AnchorRecord:
    return AnchorRecord(
        id=1,
        fact_id=1,
        rel_path=rel_path,
        line_start=line_start,
        line_end=line_end,
        sha256=sha256,
        newline_mode="lf",
        byte_size=byte_size,
        created_at="2026-01-01T00:00:00.000000Z",
    )


def test_anchor_edit_same_length_marks_stale_and_revert_recovers_valid(tmp_path: Path) -> None:
    target = tmp_path / "config.py"
    target.write_text("PORT = 8080\nDEBUG = False\n", encoding="utf-8")

    rel, ls, le, sha, size = compute_anchor(AnchorSpec("config.py", 1, 1), [tmp_path])
    rec = _make_record(rel, sha, ls, le, size)
    assert verify_anchor(rec, [tmp_path]).status is AnchorStatus.VALID

    # Same-length immediate edit (must NOT be fooled by mtime/size equality!).
    target.write_text("PORT = 9090\nDEBUG = False\n", encoding="utf-8")
    stale = verify_anchor(rec, [tmp_path])
    assert stale.status is AnchorStatus.STALE

    # Revert restores VALID automatically.
    target.write_text("PORT = 8080\nDEBUG = False\n", encoding="utf-8")
    assert verify_anchor(rec, [tmp_path]).status is AnchorStatus.VALID


def test_crlf_and_lf_produce_identical_hash(tmp_path: Path) -> None:
    f = tmp_path / "sample.txt"
    f.write_bytes(b"alpha\r\nbeta\r\n")
    _, _, _, sha_crlf, _ = compute_anchor(AnchorSpec("sample.txt"), [tmp_path])
    f.write_bytes(b"alpha\nbeta\n")
    _, _, _, sha_lf, _ = compute_anchor(AnchorSpec("sample.txt"), [tmp_path])
    assert sha_crlf == sha_lf


@pytest.mark.parametrize(
    "bad_path",
    [
        r"\\server\share\file.txt",
        "//server/share/file.txt",
        r"\\?\C:\Windows\win.ini",
        "C:secret.txt",
        "notes.txt:hidden_stream",
        "CON.txt",
        "dir/AUX./file.txt",
        "nul.json",
        "COM1",
        "../outside.txt",
        "bad\x00name.txt",
    ],
)
def test_dangerous_paths_rejected_before_fs(tmp_path: Path, bad_path: str) -> None:
    with pytest.raises(AnchorSecurityError):
        compute_anchor(AnchorSpec(bad_path), [tmp_path])


def test_empty_allowed_roots_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("ok\n", encoding="utf-8")
    with pytest.raises(AnchorSecurityError):
        compute_anchor(AnchorSpec("a.txt"), [])


def test_path_outside_allowed_root_rejected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope\n", encoding="utf-8")
    with pytest.raises(AnchorSecurityError):
        compute_anchor(AnchorSpec(str(outside)), [root])


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret\n", encoding="utf-8")
    link = root / "link.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host.")
    with pytest.raises(AnchorSecurityError):
        compute_anchor(AnchorSpec("link.txt"), [root])


def test_line_span_exceeds_max_bytes_raises(tmp_path: Path) -> None:
    f = tmp_path / "big.txt"
    f.write_bytes(b"a" * 2048)
    with pytest.raises(ValidationError, match="max hash size"):
        compute_anchor(AnchorSpec("big.txt", 1, 1), [tmp_path], max_bytes=512)


def test_batch_verification_handles_missing_and_unverified(tmp_path: Path) -> None:
    f = tmp_path / "doc.md"
    f.write_text("hello\n", encoding="utf-8")
    rel, ls, le, sha, size = compute_anchor(AnchorSpec("doc.md"), [tmp_path])
    rec_valid = _make_record(rel, sha, ls, le, size)
    rec_missing = _make_record("gone.md", sha, ls, le, size)

    res = verify_anchors_batch([rec_valid, rec_missing], [tmp_path])
    assert res[0].status is AnchorStatus.VALID
    assert res[1].status is AnchorStatus.MISSING

    unverified = verify_anchors_batch([rec_valid], None)
    assert unverified[0].status is AnchorStatus.UNVERIFIED


def test_invalid_line_span_does_not_leak_fd(tmp_path: Path) -> None:
    target = tmp_path / "fdleak.txt"
    target.write_text("line1\nline2\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="line_end must be >= line_start"):
        compute_anchor(AnchorSpec("fdleak.txt", line_start=2, line_end=1), [tmp_path])
    # On Windows an unclosed FD causes PermissionError [WinError 32].
    target.unlink()
    assert not target.exists()
