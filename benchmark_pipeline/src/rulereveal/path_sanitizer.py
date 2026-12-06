"""Scrubs local absolute filesystem paths out of user-facing text.

Applied only at the API/PDF/download boundary (see rulereveal.server's
single PathSanitizer instance, built once in create_app from ServerPaths)
-- it never changes what the server reads or writes on disk, and never
touches a check's own computed status/target/actual value. It only
rewrites the *text* those values happen to be spelled out in, replacing
an absolute path with a logical, repository-relative or bracketed label
(e.g. "configs/subset_generation.yaml" instead of
"/Users/name/.../configs/subset_generation.yaml").

Two layers, applied in order:

1. Exact substring replacement of this server's own known roots (repo
   root, home directory, and any configured data/matrices/results/preview
   roots) -- the precise, intended transform for the paths this server
   actually produces.
2. A generic regex safety net for any remaining OS-absolute-path shape
   (a macOS/Linux "/Users/..." or "/home/..." path, a Windows "C:\\..."
   path, or a temp-directory path) that didn't match a known root -- so an
   unanticipated root (a custom --matrices-root pointed elsewhere, a
   pytest tmp_path, a CI runner's home directory) can never leak raw.

Never raises: unrecognized/non-path-shaped text simply passes through
unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_WINDOWS_ABS_RE = re.compile(r"[A-Za-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\r\n]*")
_UNIX_HOME_RE = re.compile(r"/(?:Users|home)/[^\s\"'<>]+")
# Each alternative must be a COMPLETE path component, anchored by a
# following "/" or end-of-token. A bare "T" alternative (intended for
# macOS $TMPDIR's trailing ".../T/" component) previously matched the "/t"
# of any ordinary relative path -- "/threshold/..." redacted to
# "<local-path-redacted>hreshold/...", "/test/..." to
# "<local-path-redacted>est/..." -- silently corrupting every archive
# member path containing a /t component. The macOS temp shape is matched
# by the var/folders alternative instead, which already covers its "/T"
# tail, so no bare single-letter alternative is needed.
_TEMP_DIR_RE = re.compile(
    r"/(?:private/)?(?:tmp|var/folders/[^\s\"'<>]+)(?=/|[\s\"'<>]|$)(?:/[^\s\"'<>]*)?",
    re.IGNORECASE,
)

REDACTED_PATH_LABEL = "<local-path-redacted>"


class PathSanitizer:
    """Rewrites absolute filesystem paths in text/dict/list values.

    named_roots maps a logical, non-identifying label (e.g.
    "<matrices-root>") to that root's absolute path (or None, if that root
    is disabled, e.g. previews_root). repo_root converts to a
    repository-relative label instead of a bracketed one, since the
    repository's own relative paths (configs/..., docs/...) are exactly
    the safe, logical labels this task asks for -- only the absolute
    prefix up to the repo root is sensitive, never the relative tail.
    """

    def __init__(self, repo_root: Path | str, named_roots: dict[str, Path | str | None] | None = None) -> None:
        roots: list[tuple[str, str]] = []
        try:
            roots.append((str(Path.home().resolve()), "<home-dir>"))
        except OSError:
            pass
        for label, root_path in (named_roots or {}).items():
            if root_path is None:
                continue
            try:
                resolved = str(Path(root_path).resolve())
            except OSError:
                continue
            if resolved:
                roots.append((resolved, label))
        # Repo root uses the None sentinel label, meaning "convert to a
        # repository-relative path" instead of a literal bracketed
        # replacement -- it goes into the *same* length-sorted list as
        # every other root (not a separate pass applied unconditionally
        # afterwards) so that, when the repo root sits inside the home
        # directory (the common case), the longer, more specific repo-root
        # match is always tried first. Handling it as a strictly-later
        # step would let the shorter home-dir match fire first and leave
        # a mixed "<home-dir>/repo-relative-tail" string behind.
        try:
            roots.append((str(Path(repo_root).resolve()), None))
        except OSError:
            pass
        # Longest-path-first so a nested/more-specific root (e.g. the repo
        # root nested inside the home directory, or matrices_root/_staging
        # nested inside matrices_root) is matched before a shorter, less
        # specific root would otherwise swallow it.
        roots.sort(key=lambda item: len(item[0]), reverse=True)
        self._roots = roots

    def sanitize_text(self, text: Any) -> Any:
        if not isinstance(text, str) or not text:
            return text
        result = text
        for root, label in self._roots:
            if not root:
                continue
            if label is None:
                # Repo-root -> repository-relative conversion, e.g.
                # "/Users/name/repo/configs/x.yaml" -> "configs/x.yaml" --
                # never the bare repository root by itself, and never with
                # a leftover leading slash that would still read as
                # absolute.
                result = re.sub(re.escape(root) + r"[/\\]?", "", result)
            else:
                result = result.replace(root, label)
        result = _WINDOWS_ABS_RE.sub(REDACTED_PATH_LABEL, result)
        result = _UNIX_HOME_RE.sub(REDACTED_PATH_LABEL, result)
        result = _TEMP_DIR_RE.sub(REDACTED_PATH_LABEL, result)
        return result

    def sanitize_value(self, value: Any) -> Any:
        """Recursively sanitize every string in a dict/list/tuple, including
        dict keys (manifest config_checksums stores absolute paths as
        keys, not just values).
        """
        if isinstance(value, str):
            return self.sanitize_text(value)
        if isinstance(value, dict):
            return {self.sanitize_text(k) if isinstance(k, str) else k: self.sanitize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.sanitize_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.sanitize_value(v) for v in value)
        return value
