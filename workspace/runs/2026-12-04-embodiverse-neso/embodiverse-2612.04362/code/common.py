"""Shared inputs for the EmbodiVerse probe.

Every number in the thread's README is produced by one of the q*_*.py scripts
through these loaders. Nothing here hard-codes a published rate: the catalog,
the release manifest and the three leaderboard payloads are fetched from their
public URLs and cached by sha256.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[4]
DEFAULT_CACHE = WORKSPACE / "code" / "embodiverse-probe" / "cache"

URLS = {
    "catalog.js": "https://embodiverse.github.io/assets/data/task-gallery.js?v=81ca5b700f2a",
    "manifest.json": "https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse/resolve/main/manifest.json",
    "leaderboard-100.js": "https://embodiverse.github.io/assets/data/leaderboard-100.js?v=c912dbd4b0b1",
    "leaderboard-500.js": "https://embodiverse.github.io/assets/data/leaderboard-500.js?v=5d4aecd7617d",
    "leaderboard-disruptions.js": "https://embodiverse.github.io/assets/data/leaderboard-disruptions.js?v=076a2a2db297",
    "core.tar.gz": "https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse/resolve/main/embodiverse-core.tar.gz",
}

TASK_URL = "https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse/resolve/main/tasks/{}.tar.gz"

# Paper-reported aggregates, quoted with their source line in the cached Markdown.
# Line numbers refer to papers/robotics/embodiverse-2612.04362.md.
PAPER_100_RATES = {  # :127
    "GPT-6.2 Astra": 47.0, "GPT-6.2 Sol": 40.0, "Gemini 4 Neon": 36.0,
    "Claude Fable 5.2": 34.0, "GPT-6 Astra": 32.0, "Claude Opus 5.5": 29.0,
    "Gemini 4 Carbon": 20.0, "DeepSeek-V4.1-Flash": 5.0, "GLM-5.3-Flash": 5.0,
    "Grok 4.7": 3.0,
}
PAPER_500_RATES = {  # :127
    "GPT-6 Astra": 29.2, "Claude Opus 5.5": 28.6,
    "DeepSeek-V4.1-Flash": 6.8, "GLM-5.3-Flash": 4.0,
}
PAPER_DISRUPTION_SINGLE = {"GPT-6 Astra": 34.5, "Claude Opus 5.5": 35.7,
                           "DeepSeek-V4.1-Flash": 4.8, "GLM-5.3-Flash": 0.0}  # :127 / :909-919
PAPER_DISRUPTION_COMBINED = {"GPT-6 Astra": 25.0, "Claude Opus 5.5": 25.0,
                             "DeepSeek-V4.1-Flash": 0.0, "GLM-5.3-Flash": 0.0}
# Table 6 (:913-919): rate (%) by condition, four models. Task x condition counts
# are in the same table: N/M/M+O/M+E/O+E=12, O=48, E=24.
TABLE6_CONDITIONS = [
    ("N", 12), ("M", 12), ("O", 48), ("E", 24),
    ("M+O", 12), ("M+E", 12), ("O+E", 12),
]
TABLE6_RATES = {
    "GPT-6 Astra": {"N": 58.3, "M": 33.3, "O": 37.5, "E": 29.2,
                    "M+O": 25.0, "M+E": 16.7, "O+E": 33.3},
    "Claude Opus 5.5": {"N": 50.0, "M": 33.3, "O": 35.4, "E": 37.5,
                        "M+O": 33.3, "M+E": 16.7, "O+E": 25.0},
    "DeepSeek-V4.1-Flash": {"N": 8.3, "M": 16.7, "O": 4.2, "E": 0.0,
                            "M+O": 0.0, "M+E": 0.0, "O+E": 0.0},
    "GLM-5.3-Flash": {k: 0.0 for k in ("N", "M", "O", "E", "M+O", "M+E", "O+E")},
}

# docs/tasks.md (repo HEAD) lists 100 releases; the HF manifest today ships 98.
DOCS_DOMAIN_COUNTS = {"Engineering": 39, "Transport": 28, "Services": 26,
                      "Agriculture": 6, "Science": 1}


def fetch(name: str, cache: Path = DEFAULT_CACHE, url: str | None = None) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / Path(name).name
    if path.exists() and path.stat().st_size:
        return path
    urllib.request.urlretrieve(url or URLS[name], path)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_catalog(cache: Path = DEFAULT_CACHE) -> dict:
    """benchmarkCatalog lives inside a site module; brace-match the JSON literal."""
    src = fetch("catalog.js", cache).read_text(encoding="utf-8")
    start = src.index("{", src.index("export const benchmarkCatalog = "))
    depth = 0
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(src[start:i + 1])
    raise ValueError("benchmarkCatalog literal is unterminated")


def load_manifest(cache: Path = DEFAULT_CACHE) -> dict:
    return json.loads(fetch("manifest.json", cache).read_text(encoding="utf-8"))


def load_lb(name: str, cache: Path = DEFAULT_CACHE) -> dict:
    src = fetch(name, cache).read_text(encoding="utf-8")
    start = src.index("{", src.index("window.EMBODIVERSE"))
    depth = 0
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(src[start:i + 1])
    raise ValueError("leaderboard literal is unterminated")


def t_family(task_id: str) -> str:
    """Task IDs are E<embodiment>-T<domain><category>; the T prefix is the domain."""
    return task_id.split("-T")[1][0]


DOMAIN_BY_PREFIX = {"1": "Engineering", "2": "Transport", "3": "Services",
                    "4": "Agriculture", "5": "Science"}
