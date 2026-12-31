"""Serve the browser pages in ``renderer/``, for the game and the Workshop."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
from pathlib import Path

_TYPES = mimetypes.MimeTypes()  # Without what other programs on a Windows computer say a .js file is.
_POLICY = (
    "default-src 'self'; script-src 'self'{importmap}; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self' ws: wss:; frame-ancestors 'none'"
)


def content_security_policy(page: Path) -> str:
    """Allow a page only our own files; its inline import map, if it has one, is allowed by its hash."""

    _, found, rest = page.read_text(encoding="utf-8").partition('<script type="importmap">')
    digest = base64.b64encode(hashlib.sha256(rest.partition("</script>")[0].encode("utf-8")).digest()).decode("ascii")
    return _POLICY.format(importmap=f" 'sha256-{digest}'" if found else "")


def content_type(name: str) -> str:
    kind = _TYPES.guess_type(name)[0] or "text/plain"
    return kind + ("; charset=utf-8" if kind.startswith("text/") else "")


def read_page_file(root: Path, name: str) -> bytes | None:
    """Return the file, or None when there is no such file inside ``root``."""

    root = root.resolve()
    file = (root / name).resolve()
    return file.read_bytes() if file.is_relative_to(root) and file.is_file() else None


__all__ = ["content_security_policy", "content_type", "read_page_file"]
