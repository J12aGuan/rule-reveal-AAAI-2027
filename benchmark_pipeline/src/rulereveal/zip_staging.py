"""Generic, content-agnostic ZIP bundle safety/staging infrastructure,
shared by every bundle-upload flow in this app (the matrix producer's matrix
bundles, deployed-algorithm bundles, LLM case-study bundles) -- never
duplicated per bundle type.

A bundle is never trusted directly: every archive member is checked
against a caller-supplied allow-list of expected paths, rejecting
absolute paths, `..` traversal, symlinks, duplicate members, oversized
files, and executable-looking content, before a single byte is written.
Extraction always goes to an isolated staging directory first.

This module was factored out of rulereveal.matrix_upload (which now
re-exports BundleSecurityError and calls stage_zip_bundle internally) so
new bundle types reuse the exact same safety logic rather than each
re-implementing it.
"""

from __future__ import annotations

import re
import shutil
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath

MAX_MEMBER_SIZE = 50 * 1024 * 1024  # 50 MiB per file
MAX_TOTAL_BUNDLE_SIZE = 500 * 1024 * 1024  # 500 MiB per bundle
MAX_ARCHIVE_MEMBERS = 100

# Every staging entry any server-side flow creates is named exactly this
# way (a bare UUID4 directory, or "<uuid4>.zip" for an interrupted
# upload's temp archive) -- cleanup only ever recognizes this exact
# pattern, never an arbitrary name.
STAGING_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
DEFAULT_STAGING_CLEANUP_MIN_AGE_SECONDS = 24 * 60 * 60  # 24 hours

_EXECUTABLE_LIKE_SUFFIXES = (
    ".exe", ".sh", ".bat", ".cmd", ".ps1", ".dll", ".so", ".dylib", ".py", ".pyc", ".jar", ".app",
)


class BundleSecurityError(Exception):
    """Raised for any archive member that fails the safety allow-list --
    never a data-content problem."""


def normalize_member_path(name: str) -> str:
    if not name or name != name.strip():
        raise BundleSecurityError(f"malformed archive member name: {name!r}")
    if "\\" in name:
        raise BundleSecurityError(f"malformed archive member name (backslash not allowed): {name!r}")
    if name.startswith("/") or name.startswith("~"):
        raise BundleSecurityError(f"absolute path not allowed: {name!r}")
    if len(name) >= 2 and name[1] == ":":  # a Windows drive letter, e.g. "C:/..."
        raise BundleSecurityError(f"absolute path not allowed: {name!r}")
    parts = PurePosixPath(name).parts
    if ".." in parts:
        raise BundleSecurityError(f"path traversal not allowed: {name!r}")
    if any(p in (".",) for p in parts):
        raise BundleSecurityError(f"malformed archive member name: {name!r}")
    return str(PurePosixPath(name))


def check_member_security(info: zipfile.ZipInfo, seen: set[str], max_member_size: int = MAX_MEMBER_SIZE) -> str:
    key = normalize_member_path(info.filename)

    unix_mode = info.external_attr >> 16
    if unix_mode:
        if stat.S_ISLNK(unix_mode):
            raise BundleSecurityError(f"symlink archive members are not allowed: {info.filename!r}")
        if unix_mode & 0o111:
            raise BundleSecurityError(f"executable file permissions are not allowed: {info.filename!r}")

    if key.lower().endswith(_EXECUTABLE_LIKE_SUFFIXES):
        raise BundleSecurityError(f"unexpected executable-like file type: {info.filename!r}")

    if key in seen:
        raise BundleSecurityError(f"duplicate archive member: {info.filename!r}")
    seen.add(key)

    if info.file_size > max_member_size:
        raise BundleSecurityError(f"file too large: {info.filename!r} ({info.file_size} bytes > {max_member_size})")

    return key


def stage_zip_bundle(
    zip_path: str | Path,
    staging_dir: str | Path,
    expected_paths: set[str],
    *,
    max_member_size: int = MAX_MEMBER_SIZE,
    max_total_size: int = MAX_TOTAL_BUNDLE_SIZE,
    max_members: int = MAX_ARCHIVE_MEMBERS,
) -> Path:
    """Extract and validate a ZIP's structure into an isolated staging
    directory, checking every member against expected_paths (a bundle-
    type-specific allow-list -- e.g. rulereveal.matrix_upload.
    required_bundle_paths() | optional_bundle_paths() for matrix bundles,
    or a deployed-algorithm/LLM bundle's own path set). Every member is
    checked BEFORE any file is written -- a bundle that fails any check
    leaves nothing extracted.

    Raises BundleSecurityError (never a data-content validation error --
    that is the caller's own separate, content-specific validation step)
    on any traversal, symlink, duplicate, oversized, executable-looking,
    or unexpected-path member.
    """
    zip_path = Path(zip_path)
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_root_resolved = staging_dir.resolve()

    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > max_members:
            raise BundleSecurityError(f"too many archive members ({len(infos)} > {max_members})")

        seen: set[str] = set()
        keyed: list[tuple[zipfile.ZipInfo, str]] = []
        total_size = 0
        for info in infos:
            key = check_member_security(info, seen, max_member_size)
            if key not in expected_paths:
                raise BundleSecurityError(f"unexpected path outside the expected bundle structure: {info.filename!r}")
            resolved = (staging_dir / key).resolve()
            if resolved != staging_root_resolved and staging_root_resolved not in resolved.parents:
                raise BundleSecurityError(f"resolved path escapes the staging directory: {info.filename!r}")
            total_size += info.file_size
            keyed.append((info, key))
        if total_size > max_total_size:
            raise BundleSecurityError(f"bundle too large ({total_size} bytes > {max_total_size})")

        for info, key in keyed:
            target = staging_dir / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)

    return staging_dir


def cleanup_abandoned_staging_dirs(
    staging_root: str | Path,
    active_staging_ids: set[str],
    min_age_seconds: float = DEFAULT_STAGING_CLEANUP_MIN_AGE_SECONDS,
) -> list[str]:
    """Conservatively remove abandoned staging entries left behind by a
    crashed/killed server process (an in-flight upload that was never
    published or explicitly discarded), for ANY bundle type sharing this
    staging convention.

    Safety, in order, ALL of which must hold before anything is removed:
      1. Operates only on direct children of staging_root, resolved and
         confirmed to stay strictly inside it -- never elsewhere.
      2. Never follows a symlink.
      3. The child's name must exactly match STAGING_ID_RE (a bare UUID4
         directory, or "<uuid4>.zip") -- an unrecognized name is left
         untouched.
      4. staging_id must NOT be in active_staging_ids.
      5. The entry's mtime must be at least min_age_seconds old.

    Idempotent. Returns the list of resolved paths actually removed.
    """
    staging_root = Path(staging_root)
    if not staging_root.is_dir():
        return []
    staging_root_resolved = staging_root.resolve()
    now = time.time()
    removed: list[str] = []

    for child in sorted(staging_root.iterdir()):
        if child.is_symlink():
            continue
        name = child.name
        is_uuid_dir = child.is_dir() and bool(STAGING_ID_RE.match(name))
        is_uuid_zip = child.is_file() and name.endswith(".zip") and bool(STAGING_ID_RE.match(name[: -len(".zip")]))
        if not (is_uuid_dir or is_uuid_zip):
            continue
        staging_id = name[: -len(".zip")] if is_uuid_zip else name
        if staging_id in active_staging_ids:
            continue
        resolved = child.resolve()
        if resolved != staging_root_resolved and staging_root_resolved not in resolved.parents:
            continue
        try:
            age_seconds = now - child.stat().st_mtime
        except OSError:
            continue
        if age_seconds < min_age_seconds:
            continue
        try:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        except OSError:
            continue
        removed.append(str(child))

    return removed
