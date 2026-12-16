"""Pack local StreamWatch source files into a base64 tar.gz bundle for Colab sync."""

from __future__ import annotations

import base64
import io
import tarfile
from pathlib import Path

INCLUDE_PATHS = (
    "pyproject.toml",
    "README.md",
    ".env.example",
    "configs",
    "agent",
    "edge",
    "memory",
    "backend",
    "eval",
    "tests",
)


def build_colab_bundle(repo_root: str | Path = ".") -> str:
    """Return a base64-encoded tar.gz archive of the StreamWatch source tree."""
    root = Path(repo_root).resolve()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in INCLUDE_PATHS:
            target = root / rel
            if not target.exists():
                continue
            tar.add(
                target,
                arcname=rel,
                filter=lambda info: None
                if ("__pycache__" in info.name or info.name.endswith(".pyc"))
                else info,
            )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    b64 = build_colab_bundle()
    print(b64)


if __name__ == "__main__":
    main()
