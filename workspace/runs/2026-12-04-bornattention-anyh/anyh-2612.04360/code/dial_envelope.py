"""Q2 probe: operating envelope of the latency-dial rule h = ceil(2L + m), m = 2.

Extends the repo's AsyncChunkQueue semantics (code/anyh/anyh/deploy.py) to time-varying
latency L(t) and couples it to a 1-D double-integrator tracking plant so that both stalls
and stale open-loop segments cost task error. Pure numpy; no torch, no GPU.

Timing semantics copied from the repo: request when len(queue) <= L(t); the chunk lands
L(t_request) steps later with its first L(t_request) actions skipped; hold last action on
dry queue. A chunk with h <= L(t) has no fresh actions: the queue stays dry (all hold).

Parts:
  A  constant-L stall boundary: fixed h vs dial, locate the exact clip-bite point
  B  jitter absorption: how much zero-mean latency noise the m=2 margin absorbs
  C  measurement lag/bias: dial driven by L(t-k) + bias + noise
  D  tracking task: fixed-h U-curve vs dial across L (the pi-R2 dialogue)

Run:  python3 dial_envelope.py [outdir]
"""
import json
import math
import os
import sys

import numpy as np

H_MAX = 32
MARGIN = 2.0
MENU = [2, 4, 8, 16, 32]


def dial_h(t, L_now):
    """anyh.deploy.LatencyDial: clip(ceil(2L + m), 2, H_max)."""
    return int(np.clip(math.ceil(2.0 * L_now + MARGIN), 2, H_MAX))


def fixed_h(h):
    return lambda t, L_now: h


# --------------------------------------------------------------------------- queue sim
def run_queue_only(h_fn, L_fn, steps, seed):
    """Queue-only sim (parts A/B/C). h_fn(t, L_now) -> chunk length at request time."""
    rng = np.random.default_rng(seed)
    queue, in_flight, arrival = [], None, 0
    t, stalls = 0, 0
    hist_h = []
    for _ in range(steps):
        L_now = int(L_fn(t))
        if in_flight is not None and t >= arrival:
            queue, in_flight = in_flight, None
        if in_flight is None and len(queue) <= L_now:
            h = int(h_fn(t, L_now))
            hist_h.append(h)
            chunk = np.ones(h)
            if not queue and t == 0 or L_now == 0:  # cold start or no delay
                queue, _ages = list(chunk), None
            elif h > L_now:
                in_flight, arrival = list(chunk[L_now:]), t + L_now
            else:  # infeasible request: nothing fresh ever arrives -> permanent hold
                in_flight, arrival = [], t + L_now
        t += 1
        if queue:
            queue.pop(0)
        else:
            stalls += 1
    return {"stall_rate": stalls / steps,
            "mean_h": float(np.mean(hist_h)) if hist_h else float("nan")}


# --------------------------------------------------------------------------- part A
def part_a(steps=3000, reps=5):
    rows = []
    for L in range(0, 19):
        row = {"L": L}
        for h in MENU:
            row[f"fixed{h}"] = float(np.mean([
                run_queue_only(fixed_h(h), lambda t, L=L: L, steps, s)["stall_rate"]
                for s in range(reps)]))
        row["dial"] = float(np.mean([
            run_queue_only(dial_h, lambda t, L=L: L, steps, s)["stall_rate"]
            for s in range(reps)]))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- part B
def part_b(steps=3000, reps=20):
    rng = np.random.default_rng(7)
    rows = []
    for Lbar in (4, 8):
        for sigma in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
            noise = rng.normal(0, sigma, size=(reps, steps + 8))
            res = {"dial": [], "fixed_floor": [], "fixed_floor_plus4": []}
            for r in range(reps):
                seq = np.clip(np.round(Lbar + noise[r]), 0, 31).astype(int)
                L_fn = lambda t, seq=seq: int(seq[min(t, len(seq) - 1)])
                res["dial"].append(run_queue_only(dial_h, L_fn, steps, r)["stall_rate"])
                res["fixed_floor"].append(
                    run_queue_only(fixed_h(2 * Lbar + 2), L_fn, steps, r)["stall_rate"])
                res["fixed_floor_plus4"].append(
                    run_queue_only(fixed_h(2 * Lbar + 6), L_fn, steps, r)["stall_rate"])
            rows.append({"Lbar": Lbar, "sigma": sigma,
                         **{k: float(np.mean(v)) for k, v in res.items()}})
    return rows


# --------------------------------------------------------------------------- part C
def part_c(steps=3000, reps=10):
    rng = np.random.default_rng(11)
    rows = []
    for profile in ("const8", "square"):
        true_L = (np.full(steps + 8, 8) if profile == "const8" else
                  np.array([8 if ((t // 20) % 2 == 0) else 0 for t in range(steps + 8)]))
        for k in (0, 1, 2, 3, 5):
            for bias in (0, 1, 2, 4):
                res = []
                for r in range(reps):
                    noise = rng.normal(0, 0.5, size=steps + 8)
                    L_fn = lambda t, tl=true_L: int(tl[min(t, len(tl) - 1)])
                    def h_fn(t, L_now, tl=true_L, k=k, bias=bias, noise=noise):
                        tt = max(0, t - k)
                        L_hat = tl[min(tt, len(tl) - 1)] + bias + noise[min(t, len(noise) - 1)]
                        return int(np.clip(math.ceil(2.0 * max(0, L_hat) + MARGIN), 2, H_MAX))
                    res.append(run_queue_only(h_fn, L_fn, steps, r)["stall_rate"])
                rows.append({"profile": profile, "controller": "dial_lag_bias", "lag": k, "bias": bias,
                             "stall_rate": float(np.mean(res))})
        # constructive fix (as RTC does): dial on the max of the last W measured delays
        for W in (4, 10, 20):
            res = []
            for r in range(reps):
                L_fn = lambda t, tl=true_L: int(tl[min(t, len(tl) - 1)])
                def h_fn(t, L_now, tl=true_L, W=W):
                    lo = max(0, t - W + 1)
                    L_hat = int(np.max(tl[lo:t + 1]))
                    return int(np.clip(math.ceil(2.0 * L_hat + MARGIN), 2, H_MAX))
                res.append(run_queue_only(h_fn, L_fn, steps, r)["stall_rate"])
            rows.append({"profile": profile, "controller": f"dial_max{W}", "lag": 0, "bias": 0,
                         "stall_rate": float(np.mean(res))})
    return rows


# --------------------------------------------------------------------------- part D
def make_target(rng, n):
    a1, a2 = rng.uniform(2.0, 4.0), rng.uniform(0.5, 1.2)
    w1, w2 = rng.uniform(0.008, 0.02), rng.uniform(0.03, 0.06)
    p1, p2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    t = np.arange(n, dtype=float)
    return a1 * np.sin(w1 * t + p1) + a2 * np.sin(w2 * t + p2)


def plan_chunk(p, v, t, h, tgt, amax=0.5):
    """Feedforward intercept plan over h steps from p: the constant velocity that reaches
    the target's position at t + h. Gain 1/h is self-limiting, so with h > L the delayed
    loop stays stable. Chunk content is a planned trajectory, faithfully abstracting an
    action-chunking policy that outputs EE delta-position commands."""
    a = (tgt(t + h) - p) / h
    return np.full(h, float(np.clip(a, -amax, amax)))


def run_tracking(h_fn, L_fn, steps, seed, sigma_w=0.01):
    """Closed-loop toy: first-order plant (velocity command, like EE delta-position
    actions) + process noise, async chunk queue in the middle, hold = stop in place."""
    rng = np.random.default_rng(seed)
    tgt = make_target(rng, steps + 64)
    tgt_fn = lambda t: tgt[min(t, len(tgt) - 1)]
    p = float(tgt[0])  # start on the moving target
    queue, in_flight, arrival, age, pending_age = [], None, 0, [], []
    t, stalls = 0, 0
    err2, hs, ages = 0.0, [], []
    fresh_ct = exec_ct = 0
    for t in range(steps):
        L_now = int(L_fn(t))
        if in_flight is not None and t >= arrival:
            queue, age, in_flight = in_flight, pending_age, None
        if in_flight is None and len(queue) <= L_now:
            h = int(h_fn(t, L_now))
            hs.append(h)
            chunk = plan_chunk(p, 0.0, t, h, tgt_fn)
            if t == 0 or L_now == 0:
                queue, age = list(chunk), [t] * h
            else:
                fresh = max(0, h - L_now)
                in_flight, arrival = list(chunk[L_now:]), t + L_now
                pending_age = [t] * fresh  # ages of the fresh actions only
        if queue:
            a = queue.pop(0)
            ag = age.pop(0)
            ages.append(t - ag)
            fresh_ct += int(t - ag <= 3)
            exec_ct += 1
        else:
            stalls += 1
            a = 0.0  # hold: stop in place (position-controlled robot)
        p = p + a + rng.normal(0, sigma_w)
        err2 += (p - tgt_fn(t + 1)) ** 2
    return {"rmse": float(np.sqrt(err2 / steps)), "stall_rate": stalls / steps,
            "mean_h": float(np.mean(hs)) if hs else float("nan"),
            "fresh_frac": fresh_ct / max(1, exec_ct),
            "mean_age": float(np.mean(ages)) if ages else float("nan")}


def part_d(steps=2500, reps=8):
    rows = []
    for L in (0, 2, 4, 6, 8, 12, 16):
        for h in MENU + ["dial"]:
            hf = dial_h if h == "dial" else fixed_h(h)
            res = [run_tracking(hf, lambda t, L=L: L, steps, s) for s in range(reps)]
            rows.append({"L": L, "controller": f"fixed{h}" if h != "dial" else "dial",
                         "rmse": float(np.mean([r["rmse"] for r in res])),
                         "stall_rate": float(np.mean([r["stall_rate"] for r in res])),
                         "mean_h": float(np.mean([r["mean_h"] for r in res])),
                         "fresh_frac": float(np.mean([r["fresh_frac"] for r in res])),
                         "mean_age": float(np.mean([r["mean_age"] for r in res]))})
        print(f"  L={L:2d} done", flush=True)
    return rows


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(outdir, exist_ok=True)
    print("Part A: constant-L stall boundary", flush=True)
    A = part_a()
    print("Part B: jitter absorption", flush=True)
    B = part_b()
    print("Part C: lag/bias", flush=True)
    C = part_c()
    print("Part D: tracking plant", flush=True)
    D = part_d()
    with open(os.path.join(outdir, "dial_envelope_results.json"), "w") as f:
        json.dump({"A_constant_L": A, "B_jitter": B, "C_lag_bias": C, "D_tracking": D}, f, indent=1)
    print("results written to", os.path.join(outdir, "dial_envelope_results.json"), flush=True)


if __name__ == "__main__":
    main()
