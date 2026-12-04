"""Q2b: drive the real fault engine on synthetic numeric channels.

Imports SensorPipeline straight from the public embodiverse-core package (no
simulator, no Isaac Sim) and answers three questions the paper asserts but does
not quantify:

  1. is a disrupted episode reproducible bit-for-bit from its seed?
  2. which faults announce themselves in the delivered payload, and which can
     only be inferred by interaction?
  3. how many interactions does a scale/bias fault need before an agent's
     estimate of the *composite* gain is within 1%, under iid and correlated
     noise?

Run:  python3 q2_probe_identifiability.py     (needs numpy, pyyaml)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

import common as C

sys.path.insert(0, str(C.DEFAULT_CACHE / "core"))
from embodiverse.experiments.sensors import Sensor, SensorPipeline  # noqa: E402

OUT = Path(__file__).parent / "results"


class Channel:
    """A single-joint channel: the plant gain is unknown to the agent."""

    def __init__(self, gain: float = 1.0):
        self.gain = gain
        self.command = 0.0
        self.reads = 0

    def read(self):
        self.reads += 1
        return np.array([self.gain * self.command], dtype=float)


def pipeline(channel: Channel, transforms: list[dict], seed: int = 0) -> SensorPipeline:
    sensor = Sensor(id="joint_0", unit="m", shape=(1,), read=channel.read, kind="numeric")
    faults = [{"target": "joint_0", "transforms": transforms}]
    return SensorPipeline([sensor], faults, seed)


def run(pipe: SensorPipeline, channel: Channel, commands, sim_dt: float = 0.08):
    out = []
    for step, u in enumerate(commands):
        channel.command = u
        out.append(pipe.sample(step, step * sim_dt)["joint_0"])
    return out


def fit(y: np.ndarray, u: np.ndarray) -> tuple[float, np.ndarray]:
    """OLS through the origin for gain; intercept as the residual mean."""
    c = float(y @ u / (u @ u))
    b = float(np.mean(y - c * u))
    sse = float(((y - c * u - b) ** 2).sum())
    dof = max(1, len(u) - 2)
    se = math.sqrt(sse / dof / (u @ u))
    return c, se


def main() -> None:
    rng = np.random.default_rng(7)
    result: dict = {}

    # ---- 1. determinism of the seed-derived streams ----
    det = {}
    probe_commands = np.random.default_rng(11).uniform(0, 1, 30).tolist()
    for label, transforms in {
        "bias": [{"op": "bias", "value": [0.0], "unit": "m", "std": [0.01]}],
        "noise_ar1": [{"op": "noise", "distribution": "normal", "std": [0.02],
                       "unit": "m", "correlation": 0.9}],
        "delay": [{"op": "delay", "samples": 4}],
        "dropout": [{"op": "dropout", "probability": 0.4}],
    }.items():
        runs = []
        for seed in (0, 0, 1):
            ch = Channel()
            pipe = pipeline(ch, transforms, seed)
            runs.append(json.dumps(run(pipe, ch, probe_commands)))
        det[label] = {"same_seed_identical": runs[0] == runs[1],
                      "other_seed_identical": runs[0] == runs[2]}
    result["determinism"] = det

    # ---- 2. what the payload reveals ----
    payload = {}
    ch = Channel()
    pipe = pipeline(ch, [{"op": "delay", "samples": 3}])
    rows = run(pipe, ch, [0.1, 0.2, 0.3, 0.4, 0.5])
    payload["delay"] = {"sample_step": [r["sample_step"] for r in rows],
                        "delivery_step": [r["delivery_step"] for r in rows],
                        "values": [r["value"] for r in rows],
                        "lag_detectable_from_metadata":
                            rows[-1]["delivery_step"] - rows[-1]["sample_step"] == 3}
    ch = Channel()
    pipe = pipeline(ch, [{"op": "dropout", "probability": 1.0}])
    rows = run(pipe, ch, [0.1, 0.2])
    payload["dropout"] = {"valid": [r["valid"] for r in rows], "value": [r["value"] for r in rows]}
    ch = Channel()
    pipe = pipeline(ch, [{"op": "freeze"}])
    rows = run(pipe, ch, [0.0, 0.5, 0.9, 0.2])
    payload["freeze"] = {"values": [r["value"] for r in rows],
                         "sample_steps": [r["sample_step"] for r in rows]}
    ch = Channel()
    pipe = pipeline(ch, [{"op": "scale", "factor": 0.7},
                         {"op": "bias", "value": [0.05], "unit": "m"}])
    rows = run(pipe, ch, [0.0, 1.0])
    payload["scale_bias"] = {"commanded": [0.0, 1.0],
                             "delivered": [r["value"] for r in rows],
                             "note": "an agent sees 0.05 and 0.75; neither 0.7 nor 0.05 "
                                     "is separable from the unknown plant gain"}
    result["payload"] = payload

    # ---- 3. sample cost to pin the composite gain within 1% ----
    # Plant gain 1.0, fault scale 0.8: the agent can only estimate 0.8.
    grids = {
        "iid_sigma0.02": {"std": 0.02, "correlation": 0.0},
        "ar1_rho0.9_sigma0.02": {"std": 0.02, "correlation": 0.9},
        "ar1_rho0.99_sigma0.02": {"std": 0.02, "correlation": 0.99},
    }
    sizes = [10, 20, 40, 80, 160, 320, 640, 1280, 2560]
    trials = 64
    cost = {}
    for label, spec in grids.items():
        curve, nominal = [], []
        for T in sizes:
            hits, estimates, ses = 0, [], []
            for trial in range(trials):
                ch = Channel(gain=1.0)
                pipe = pipeline(ch, [{"op": "scale", "factor": 0.8},
                                     {"op": "noise", "distribution": "normal",
                                      "unit": "m", **spec}], seed=trial)
                u = np.random.default_rng(1000 + trial).uniform(0.2, 1.0, T)
                rows = run(pipe, ch, u.tolist())
                y = np.array([r["value"][0] for r in rows])
                c, se = fit(y, u)
                hits += abs(c / 0.8 - 1) <= 0.01
                estimates.append(c)
                ses.append(se)
            curve.append({"T": T, "frac_within_1pct": hits / trials,
                          "sd_estimate": float(np.std(estimates)),
                          "median_nominal_se": float(np.median(ses))})
            nominal.append(float(np.std(estimates)) / max(1e-12, float(np.median(ses))))
        cost[label] = {"curve": curve,
                       "min_T_for_90pct": next((c["T"] for c in curve
                                                if c["frac_within_1pct"] >= 0.9), None),
                       "nominal_se_understatement_at_best_T": round(nominal[-1], 2)}
    result["identification_cost"] = cost

    # ---- 4. bias-only fault: constant offset, invisible without a reference ----
    ch = Channel(gain=1.0)
    pipe = pipeline(ch, [{"op": "bias", "value": [0.0], "unit": "m", "std": [0.02]}], seed=3)
    rows = run(pipe, ch, [0.0] * 5)
    result["bias_with_no_command"] = {
        "delivered": [r["value"][0] for r in rows],
        "note": "holding the command at zero still returns a nonzero reading; one probe "
                "reveals that an offset exists, not its size relative to the plant",
    }

    OUT.mkdir(exist_ok=True)
    (OUT / "q2_probe.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1)[:4000])


if __name__ == "__main__":
    main()
