"""Download public benchmark data into a local, git-ignored directory.

ToolBench's official release is a multi-gigabyte archive.  For a reproducible
benchmark we only need a bounded, deterministic sample of per-query answer
files, which a Hugging Face mirror serves individually.

Nothing downloaded here is committed: `data/` is git-ignored.
"""

from __future__ import annotations

import functools
import json
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

TOOLBENCH_REPO = "Adorg/ToolBench"
API_URL = "https://huggingface.co/api/datasets/{repo}"
FILE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
USER_AGENT = "a2acompress/1.0 (dataset fetch)"


@functools.lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    """Python installs on macOS often ship without a usable root store."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:  # pragma: no cover - depends on the environment
        return ssl.create_default_context()


def _get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        return response.read()


def list_toolbench_files(repo: str = TOOLBENCH_REPO, groups: Iterable[str] = ("G1", "G2", "G3")) -> list[str]:
    payload = json.loads(_get(API_URL.format(repo=repo)).decode("utf-8"))
    wanted = tuple(f"answer/{group}_answer/" for group in groups)
    files = [
        sibling["rfilename"]
        for sibling in payload.get("siblings", [])
        if sibling.get("rfilename", "").startswith(wanted)
        and sibling["rfilename"].endswith(".json")
    ]
    return sorted(files)


def fetch_toolbench(
    destination: Path,
    limit: int = 200,
    repo: str = TOOLBENCH_REPO,
    groups: Iterable[str] = ("G1", "G2", "G3"),
) -> dict[str, object]:
    """Fetch a deterministic sample of ToolBench answer files.

    The sample is a stride over the sorted file list so that all groups are
    represented and the selection does not depend on download order.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    available = list_toolbench_files(repo=repo, groups=groups)
    if not available:
        raise RuntimeError(f"no answer files listed for {repo}")

    stride = max(1, len(available) // limit)
    selected = available[::stride][:limit]

    downloaded, skipped, failed = 0, 0, []
    for path in selected:
        target = destination / Path(path).name
        if target.exists() and target.stat().st_size > 0:
            skipped += 1
            continue
        try:
            payload = _get(FILE_URL.format(repo=repo, path=path))
        except (urllib.error.URLError, TimeoutError) as error:
            failed.append(f"{path}: {error}")
            continue
        target.write_bytes(payload)
        downloaded += 1

    return {
        "repo": repo,
        "available": len(available),
        "selected": len(selected),
        "downloaded": downloaded,
        "already_present": skipped,
        "failed": failed,
        "destination": str(destination),
    }
