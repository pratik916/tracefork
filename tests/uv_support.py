"""Skip guard for tests that run `uv build --clear`."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

# First release with `uv build --clear`; keep in sync with CONTRIBUTING.md.
MIN_UV_VERSION = (0, 9, 6)
_MIN_UV = ".".join(map(str, MIN_UV_VERSION))


def uv_build_skip_reason() -> str | None:
    """Why `uv build --clear` cannot run here, or None when it can."""
    uv_path = shutil.which("uv")
    if uv_path is None:
        return f"uv not on PATH (packaging tests need uv >= {_MIN_UV})"
    output = subprocess.run(
        [uv_path, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    match = re.match(r"uv (\d+)\.(\d+)\.(\d+)", output)
    if match is None:
        return f"cannot parse uv version from {output!r} (packaging tests need uv >= {_MIN_UV})"
    if tuple(map(int, match.groups())) < MIN_UV_VERSION:
        found = ".".join(match.groups())
        return f"uv {found} is too old: `uv build --clear` needs uv >= {_MIN_UV}"
    return None


def require_uv_build() -> None:
    """Skip the calling test or fixture unless `uv build --clear` is usable."""
    reason = uv_build_skip_reason()
    if reason is not None:
        pytest.skip(reason)
