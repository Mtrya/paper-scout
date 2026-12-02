"""Shared loaders for the CALVIN-MAX probes in this thread.

The per-case results are the public release (Hugging Face `savoji/CALVIN-MAX`), mirrored
locally under the ignored workspace bench at `code/calvin-max-data/results/cases/`. All
aggregation reuses the release's own code (`code/CALVIN-MAX/scripts/compare_policies.py`
and `code/CALVIN-MAX/src/max_core/stats.py`) so that a number differing from the paper's
means the data differ, not the estimator.

Two scoring conventions are used deliberately:
- `realized`: only cases whose arms actually ran (Pre and Mid both completed).  This is the
  convention of the paper's channel comparisons (Sec. 3.3, "Comparisons between channels
  use realized cases").
- `zero_fill`: every assigned case; `event_unrealizable` and `trigger_unreached` keep their
  Base outcome in Pre and Mid, as inherited from LIBERO-MAX
  (`code/LIBERO-MAX/docs/BENCHMARK_SPEC.md`, "All headline rates use the full frozen
  denominator").  Their paired differences are exactly zero, so they dilute.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
WORKSPACE = HERE.parents[4]  # workspace/runs/<run>/<thread>/code/common.py
RUN = HERE.parents[2]
ASSETS = RUN / "assets"
OUT = HERE.parent / "out"
REPO = WORKSPACE / "code" / "CALVIN-MAX"
DATA = WORKSPACE / "code" / "calvin-max-data" / "results" / "cases"

sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

from aggregate import load as load_cases  # noqa: E402
from compare_policies import CHANNEL, bootstrap_channels, bootstrap_pooled  # noqa: E402
from max_core.stats import chain_bootstrap  # noqa: E402

OUT.mkdir(exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

# id, display name, family, actions predicted / executed per query (Table 2)
POLICIES = [
    ("flower", "FLOWER", "VLA", 10, 10),
    ("xvla", "X-VLA", "VLA", 30, 20),
    ("pi05", "pi0.5", "VLA", 5, 5),
    ("univla", "UniVLA", "VLA", 12, 12),
    ("oft", "OpenVLA-OFT", "VLA", 1, 1),
    ("mode", "MoDE", "Diffusion", 10, 10),
    ("dda", "3D Diffuser Actor", "Diffusion", 19, 19),
    ("gr1", "GR-1", "Predictive", 1, 1),
    ("seer", "Seer-Large", "Predictive", 1, 1),
    ("rf", "RoboFlamingo", "VLM+LSTM", 1, 1),
]
IDS = [p[0] for p in POLICIES]
NAME = {p[0]: p[1] for p in POLICIES}
HQ = {p[0]: (p[3], p[4]) for p in POLICIES}
REPLAN_EVERY_STEP = ["oft", "gr1", "seer", "rf"]


def cases(policy: str):
    return load_cases([DATA / f"{policy}_maxA" / "results.jsonl"])


def pairs_realized(policy: str):
    """(chain, channel, pre, mid, change_type) on cases whose event was realized."""
    out = []
    for cid, c in cases(policy).items():
        d = parse(cid)
        ch = CHANNEL.get(d["change_type"])
        if ch is None or d["track"] not in ("core", "new"):
            continue
        if c.get("status") or "pre" not in c or "mid" not in c:
            continue
        out.append((d["chain"], ch, c["pre"]["event_success"], c["mid"]["event_success"], d["change_type"]))
    return out


def pairs_zero_fill(policy: str):
    """(chain, channel, pre, mid, change_type) on every assigned case, Base-copied when unrealized."""
    out = []
    for cid, c in cases(policy).items():
        d = parse(cid)
        ch = CHANNEL.get(d["change_type"])
        if ch is None or d["track"] not in ("core", "new"):
            continue
        if c.get("status"):
            y = c["y0"]
            out.append((d["chain"], ch, y, y, d["change_type"]))
        elif "pre" in c and "mid" in c:
            out.append((d["chain"], ch, c["pre"]["event_success"], c["mid"]["event_success"], d["change_type"]))
    return out


def parse(case_id: str):
    parts = case_id.split("-")
    return {"track": parts[0], "change_type": parts[1], "chain": parts[-1], "k": int(parts[-2][1:])}


def quad(pairs, keep=None):
    """Strip to the 4-tuple the release's bootstrap takes, optionally keeping some change types."""
    if keep is None:
        return [p[:4] for p in pairs]
    return [p[:4] for p in pairs if p[4] in keep]


def pooled(pairs_by_policy, n_boot=5000):
    """Equal-weight mean over policies, chains resampled jointly. Returns pp, not fractions."""
    o = bootstrap_pooled({k: quad(v) for k, v in pairs_by_policy.items()}, n_boot=n_boot)
    return {ch: {"pp": 100 * o[ch]["estimate"], "ci": [100 * v for v in o[ch]["ci95"]],
                 "p": o[ch]["p_one_sided_gt0"], "n": sum(1 for v in pairs_by_policy.values() for p in v
                                                         if ch == "interaction" or p[1] == ch)}
            for ch in ("perceptual", "physical", "interaction")}


def per_policy_channels(pairs, n_boot=5000):
    """bootstrap_channels on one policy's pair list."""
    o = bootstrap_channels(quad(pairs), n_boot=n_boot)
    return {ch: {"pp": 100 * o[ch]["estimate"], "ci": [100 * v for v in o[ch]["ci95"]],
                 "p": o[ch]["p_one_sided_gt0"], "n": o[ch]["n"]} for ch in o}


def diff_ci(chains, a, b, n_boot=5000):
    """Chain-cluster bootstrap of mean(b) - mean(a), in pp."""
    point, lo, hi = chain_bootstrap(lambda x, y: y.mean() - x.mean(), chains, a, b, n_boot=n_boot)
    return 100 * point, [100 * lo, 100 * hi]


def fmt(est, ci):
    return f"{est:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]"