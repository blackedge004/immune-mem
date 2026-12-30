"""Disk-verified evidence provenance anchors with strict root containment and SHA-256."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Sequence
from pathlib import Path

from .models import (
    AnchorRecord,
    AnchorSecurityError,
    AnchorSpec,
    AnchorStatus,
    AnchorVerification,
    ValidationError,
)

# Hard cap on bytes read per file verification (prevents OOM on minified/huge files).
MAX_HASH_BYTES = 5 * 1024 * 1024  # 5 MiB

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:[/\\]")
_DRIVE_RELATIVE_RE = re.compile(r"^[A-Za-z]:(?![/\\])")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        "CLOCK$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _normalize_roots(allowed_roots: Sequence[str | Path]) -> tuple[Path, ...]:
    if not allowed_roots:
        raise AnchorSecurityError("allowed_roots must contain at least one directory.")
    roots: list[Path] = []
    for raw in allowed_roots:
        p = Path(raw).resolve(strict=False)
        roots.append(p)
    return tuple(roots)


def _is_within_root(candidate: Path, root: Path) -> bool:
    cand_norm = os.path.normcase(os.path.abspath(str(candidate)))
    root_norm = os.path.normcase(os.path.abspath(str(root)))
    try:
        return os.path.commonpath([cand_norm, root_norm]) == root_norm
    except ValueError:
        return False


def _validate_raw_path_string(raw: str) -> None:
    if not raw or not raw.strip():
        raise AnchorSecurityError("Anchor path must not be empty.")
    if "\x00" in raw:
        raise AnchorSecurityError("Anchor path contains NUL byte.")
    # Block UNC / Windows device paths before any stat/resolve call.
    if raw.startswith(("\\\\", "//")):
        raise AnchorSecurityError(f"UNC or device paths are forbidden: {raw!r}")
    if _DRIVE_RELATIVE_RE.match(raw):
        raise AnchorSecurityError(f"Drive-relative Windows paths are forbidden: {raw!r}")

    # Block NTFS Alternate Data Streams (':' anywhere outside X:/ or X:\ prefix).
    colon_check = raw[2:] if _DRIVE_PREFIX_RE.match(raw) else raw
    if ":" in colon_check:
        raise AnchorSecurityError(f"NTFS alternate data streams are forbidden: {raw!r}")

    # Validate each path component for reserved Windows device names.
    normalized = raw.replace("\\", "/")
    for part in normalized.split("/"):
        if not part or part in (".", ".."):
            continue
        if _DRIVE_PREFIX_RE.match(part + "/"):
            continue
        stripped = part.rstrip(" .")
        stem = stripped.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise AnchorSecurityError(f"Reserved Windows device name is forbidden: {part!r}")


def _is_reparse_or_link(path: Path) -> tuple[bool, os.stat_result | None]:
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        return False, None
    if stat.S_ISLNK(lst.st_mode):
        return True, lst
    reparse_tag = getattr(lst, "st_reparse_tag", 0)
    if reparse_tag:
        return True, lst
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            if isjunction(path):
                return True, lst
        except OSError:
            pass
    return False, lst


def _resolve_contained_path(
    raw_path: str,
    roots: tuple[Path, ...],
) -> tuple[Path, Path, str, os.stat_result]:
    """Resolve and strictly contain an anchor path within ``roots``.

    Returns ``(matched_root, abs_path, canonical_rel_posix, lstat_result)``.
    """
    _validate_raw_path_string(raw_path)

    candidate_raw = Path(raw_path)
    matched_root: Path | None = None
    rel_parts: list[str] = []

    if candidate_raw.is_absolute():
        abs_unverified = Path(os.path.abspath(str(candidate_raw)))
        for root in roots:
            if _is_within_root(abs_unverified, root):
                matched_root = root
                rel = os.path.relpath(str(abs_unverified), str(root))
                rel_parts = [p for p in rel.replace("\\", "/").split("/") if p and p != "."]
                break
        if matched_root is None:
            raise AnchorSecurityError(f"Anchor path escapes allowed roots: {raw_path!r}")
    else:
        for part in raw_path.replace("\\", "/").split("/"):
            if not part or part == ".":
                continue
            if part == "..":
                raise AnchorSecurityError(
                    f"Parent traversal '..' is forbidden in relative anchors: {raw_path!r}"
                )
            rel_parts.append(part)
        if not rel_parts:
            raise AnchorSecurityError(f"Anchor path must point to a file: {raw_path!r}")
        for root in roots:
            probe = root.joinpath(*rel_parts)
            if os.path.lexists(probe):
                matched_root = root
                break
        if matched_root is None:
            matched_root = roots[0]

    # Walk each component from matched_root rejecting symlinks and junctions.
    current = matched_root
    last_stat: os.stat_result | None = None
    for part in rel_parts:
        current = current / part
        is_bad, lst = _is_reparse_or_link(current)
        if is_bad:
            raise AnchorSecurityError(
                f"Symlink or reparse point forbidden in anchor path: {part!r}"
            )
        last_stat = lst

    if not _is_within_root(current, matched_root):
        raise AnchorSecurityError(f"Resolved anchor escapes root: {raw_path!r}")
    if last_stat is None:
        raise FileNotFoundError(f"Anchor file does not exist: {raw_path!r}")

    rel_posix = "/".join(rel_parts)
    return matched_root, current, rel_posix, last_stat


def _open_regular_file_checked(path: Path, expected_lstat: os.stat_result) -> int:
    """Open file safely without following symlinks and verify identity via fstat."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    fd = os.open(str(path), flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise AnchorSecurityError(f"Anchor target is not a regular file: {path.name}")
        if (
            expected_lstat.st_ino
            and fst.st_ino
            and (expected_lstat.st_dev != fst.st_dev or expected_lstat.st_ino != fst.st_ino)
        ):
            raise AnchorSecurityError(f"TOCTOU mismatch detected for anchor: {path.name}")
        return fd
    except Exception:
        os.close(fd)
        raise


def _hash_fd_bytes(
    fd: int,
    *,
    line_start: int | None = None,
    line_end: int | None = None,
    max_bytes: int = MAX_HASH_BYTES,
) -> tuple[str, int]:
    """Stream-hash full file or 1-based inclusive line span with LF normalization.

    Enforces ``max_bytes`` total bytes read even on single-line minified files.
    """
    with os.fdopen(fd, "rb", closefd=True) as handle:
        if line_start is not None and line_start < 1:
            raise ValidationError("line_start must be >= 1.")
        if line_end is not None and line_end < 1:
            raise ValidationError("line_end must be >= 1.")
        if line_start is not None and line_end is not None and line_end < line_start:
            raise ValidationError("line_end must be >= line_start.")

        hasher = hashlib.sha256()
        bytes_read = 0
        chunk_size = 65536

        if line_start is None and line_end is None:
            pending_cr = False
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > max_bytes:
                    raise ValidationError(
                        f"Anchor file exceeds max hash size ({max_bytes} bytes)."
                    )
                if pending_cr:
                    chunk = b"\r" + chunk
                    pending_cr = False
                if chunk.endswith(b"\r"):
                    pending_cr = True
                    chunk = chunk[:-1]
                hasher.update(chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
            if pending_cr:
                hasher.update(b"\n")
            return hasher.hexdigest(), bytes_read

        # Bounded line-span mode.
        start = line_start or 1
        end = line_end
        current_line = 0
        matched_any = False
        while True:
            remaining = max_bytes - bytes_read + 1
            if remaining <= 0:
                raise ValidationError(
                    f"Anchor file exceeds max hash size ({max_bytes} bytes)."
                )
            line = handle.readline(remaining)
            if not line:
                break
            bytes_read += len(line)
            if bytes_read > max_bytes:
                raise ValidationError(
                    f"Anchor file exceeds max hash size ({max_bytes} bytes)."
                )
            current_line += 1
            if current_line >= start and (end is None or current_line <= end):
                matched_any = True
                hasher.update(line.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
            if end is not None and current_line >= end:
                break
        if not matched_any:
            raise ValidationError(
                f"Line span {start}-{end or 'EOF'} exceeds file length ({current_line} lines)."
            )
        return hasher.hexdigest(), bytes_read


def compute_anchor(
    spec: AnchorSpec,
    allowed_roots: Sequence[str | Path],
    *,
    max_bytes: int = MAX_HASH_BYTES,
) -> tuple[str, int | None, int | None, str, int]:
    """Compute a verified disk anchor tuple.

    Returns ``(rel_posix_path, line_start, line_end, sha256_hex, byte_size)``.
    """
    roots = _normalize_roots(allowed_roots)
    _root, abs_path, rel_posix, lst = _resolve_contained_path(spec.path, roots)
    fd = _open_regular_file_checked(abs_path, lst)
    sha256, byte_size = _hash_fd_bytes(
        fd,
        line_start=spec.line_start,
        line_end=spec.line_end,
        max_bytes=max_bytes,
    )
    return rel_posix, spec.line_start, spec.line_end, sha256, byte_size


def verify_anchor(
    anchor: AnchorRecord,
    allowed_roots: Sequence[str | Path] | None,
    *,
    max_bytes: int = MAX_HASH_BYTES,
) -> AnchorVerification:
    """Verify a persisted anchor live against local disk."""
    if not allowed_roots:
        return AnchorVerification(
            anchor=anchor,
            status=AnchorStatus.UNVERIFIED,
            reason="No allowed_roots configured for disk verification.",
        )
    try:
        roots = _normalize_roots(allowed_roots)
        _root, abs_path, _rel, lst = _resolve_contained_path(anchor.rel_path, roots)
        fd = _open_regular_file_checked(abs_path, lst)
        current_sha, _size = _hash_fd_bytes(
            fd,
            line_start=anchor.line_start,
            line_end=anchor.line_end,
            max_bytes=max_bytes,
        )
    except AnchorSecurityError as exc:
        return AnchorVerification(anchor=anchor, status=AnchorStatus.BLOCKED, reason=str(exc))
    except FileNotFoundError as exc:
        return AnchorVerification(anchor=anchor, status=AnchorStatus.MISSING, reason=str(exc))
    except ValidationError as exc:
        return AnchorVerification(anchor=anchor, status=AnchorStatus.STALE, reason=str(exc))
    except OSError as exc:
        return AnchorVerification(anchor=anchor, status=AnchorStatus.MISSING, reason=str(exc))

    if current_sha == anchor.sha256:
        return AnchorVerification(
            anchor=anchor,
            status=AnchorStatus.VALID,
            current_sha256=current_sha,
        )
    return AnchorVerification(
        anchor=anchor,
        status=AnchorStatus.STALE,
        current_sha256=current_sha,
        reason="SHA-256 mismatch: file content changed on disk.",
    )


def verify_anchors_batch(
    anchors: Sequence[AnchorRecord],
    allowed_roots: Sequence[str | Path] | None,
    *,
    max_bytes: int = MAX_HASH_BYTES,
) -> list[AnchorVerification]:
    """Verify multiple anchors, memoizing identical (rel_path, line_start, line_end) checks."""
    if not anchors:
        return []
    if not allowed_roots:
        return [
            AnchorVerification(
                anchor=a,
                status=AnchorStatus.UNVERIFIED,
                reason="No allowed_roots configured for disk verification.",
            )
            for a in anchors
        ]
    cache: dict[tuple[str, int | None, int | None], tuple[AnchorStatus, str | None, str]] = {}
    results: list[AnchorVerification] = []
    for anchor in anchors:
        key = (anchor.rel_path, anchor.line_start, anchor.line_end)
        cached = cache.get(key)
        if cached is not None:
            status, sha, reason = cached
            if status is AnchorStatus.VALID:
                final_status = AnchorStatus.VALID if sha == anchor.sha256 else AnchorStatus.STALE
                final_reason = (
                    "" if final_status is AnchorStatus.VALID else "SHA-256 mismatch."
                )
            else:
                final_status = status
                final_reason = reason
            results.append(
                AnchorVerification(
                    anchor=anchor,
                    status=final_status,
                    current_sha256=sha,
                    reason=final_reason,
                )
            )
            continue

        ver = verify_anchor(anchor, allowed_roots, max_bytes=max_bytes)
        if ver.current_sha256 is not None:
            cache[key] = (AnchorStatus.VALID, ver.current_sha256, "")
        else:
            cache[key] = (ver.status, None, ver.reason)
        results.append(ver)
    return results


def summarize_anchor_status(verifications: Sequence[AnchorVerification]) -> AnchorStatus:
    """Aggregate per-anchor verification statuses for a single fact."""
    if not verifications:
        return AnchorStatus.UNVERIFIED
    statuses = {v.status for v in verifications}
    for priority in (
        AnchorStatus.BLOCKED,
        AnchorStatus.MISSING,
        AnchorStatus.STALE,
        AnchorStatus.UNVERIFIED,
    ):
        if priority in statuses:
            return priority
    return AnchorStatus.VALID
