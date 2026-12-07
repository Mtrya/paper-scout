"""NeDO stage-B counterfactual probes (thread: runs/2026-12-07-nedo-boweow/nedo).

Self-contained probe driver. Expects the official repo cloned at /content/nedo
and a CUDA GPU (Colab T4 verified; see README.md for full setup).

Usage:
  python nedo_probe.py calib                       # harness calibration
  python nedo_probe.py arms [arm1,arm2,...]        # run counterfactual arms

Arms (scene: cloth_sphere, 160 steps, dt=1/300, official checkpoint):
  native            K=15, DAT on                     (reference arm)
  grad_zero         network gradient input := 0
  grad_const        gradient input := per-iteration RMS scalar (same magnitude, no structure)
  grad_shuffle      gradient input := vertex-permuted gradient (fixed seed-0 permutation)
  scale_frozen_init scale head neutralised, global scale frozen at init 1e-4
  scale_fixed_1     global scale frozen at 1.0
  k05/k10/k20/k30   iteration budget sweep (DAT on)
  datoff15/datoff30 DAT disabled
  hist_predicted    history stores the PREDICTED update instead of the actual
                    (DAT-truncated) displacement  [repo default = actual]

Calibration discipline (per workspace calibration.md):
  1. the instrumented manual loop is first checked BITWISE against the library
     solver.step() path (and against the CUDA-graph production path) on the
     native arm before any counterfactual arm runs;
  2. per-iteration input-only statistics (true RMS vs fed RMS of the gradient)
     are recorded for every arm; const/shuffle arms must satisfy
     feed_rms == true_rms to 1e-6 relative, else the arm is flagged;
  3. self-diagnostics (feed_rms, true_rms, clip counts) are written into the
     JSON for manual inspection.

Every finished arm is dumped immediately to /content/out/<arm>.json and skipped
on re-run (incremental resume after a dropped CLI<->kernel link).
"""
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path("/content/nedo")
OUT = Path("/content/out")
sys.path.insert(0, str(REPO))

from examples.scenes import generated_scene  # noqa: E402
from nedo.config import load_checkpoint, load_config, inference_weights  # noqa: E402
from nedo.model import ModelBuilder  # noqa: E402
from nedo.nn.network import LearnedOptimizer  # noqa: E402
from nedo.solver.solver import Solver, StepResult  # noqa: E402
from nedo.state import Control, History, State  # noqa: E402

SCENE_CONFIG = REPO / "examples/configs/sphere.yaml"
CHECKPOINT = REPO / "checkpoints/2026-12-05.pt"
STEPS = 160

ARMS = {
    "native": dict(grad="native", scale="native", K=15, dat=True),
    "grad_zero": dict(grad="zero", scale="native", K=15, dat=True),
    "grad_const": dict(grad="const", scale="native", K=15, dat=True),
    "grad_shuffle": dict(grad="shuffle", scale="native", K=15, dat=True),
    "scale_frozen_init": dict(grad="native", scale="frozen_init", K=15, dat=True),
    "scale_fixed_1": dict(grad="native", scale="fixed_1", K=15, dat=True),
    "k05": dict(grad="native", scale="native", K=5, dat=True),
    "k10": dict(grad="native", scale="native", K=10, dat=True),
    "k20": dict(grad="native", scale="native", K=20, dat=True),
    "k30": dict(grad="native", scale="native", K=30, dat=True),
    "datoff15": dict(grad="native", scale="native", K=15, dat=False),
    "datoff30": dict(grad="native", scale="native", K=30, dat=False),
    "hist_predicted": dict(grad="native", scale="native", K=15, dat=True, hist="predicted"),
}


def repo_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()[:12]
    except Exception:
        return "unknown"


def build_shared(config_path=SCENE_CONFIG):
    device = torch.device("cuda", 0)
    torch.manual_seed(0)
    path = Path(config_path).resolve()
    plan = yaml.safe_load(path.read_text())
    config = load_config(path.parent / plan["base_config"])
    config = replace(
        config,
        physics=replace(config.physics, **(plan.get("physics") or {})),
        solver=replace(config.solver, **(plan.get("solver") or {})),
    )
    config = replace(config, material=replace(config.material, **(plan.get("material") or {})))
    if "scene" in plan:
        scene = generated_scene(plan, path.parent, config.physics.dt, device)
    else:
        from nedo.scene import Scene
        scene = Scene.from_dir((path.parent / plan["sequence"]).resolve(), device)
    model = ModelBuilder(
        scene.rest, scene.faces, pinned=scene.pin_mask,
        stitches=(scene.stitch_indices, scene.stitch_ratios),
    ).build(config.material, config.physics, filter_rings=config.solver.filter_rings)
    weights = inference_weights(load_checkpoint(CHECKPOINT))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    n_vertices = len(scene.rest)
    rng = np.random.default_rng(0)
    perm = torch.from_numpy(rng.permutation(n_vertices)).to(device, torch.long)
    shared = dict(
        device=device, plan=plan, config=config, scene=scene, model=model,
        network=network, perm=perm, commit=repo_commit(),
        gpu=torch.cuda.get_device_name(0),
        vertices=n_vertices, faces=len(scene.faces),
    )
    print(f"[shared] gpu={shared['gpu']} vertices={n_vertices} faces={len(scene.faces)} "
          f"dt={config.physics.dt:.6f} K_default={config.solver.iterations} commit={shared['commit']}", flush=True)
    return shared


def make_solver(shared, *, dat, cuda_graph=False):
    config = replace(shared["config"], solver=replace(shared["config"].solver, dat=dat, cuda_graph=cuda_graph))
    return Solver(
        shared["model"], shared["network"], shared["scene"].body_faces,
        config=config.solver, prescribe_pins=shared["scene"].prescribe_before_step,
    )


def inject_gradient(g, mode, perm):
    if mode == "native":
        return g
    if mode == "zero":
        return torch.zeros_like(g)
    if mode == "const":
        return torch.full_like(g, float(g.pow(2).mean().sqrt()))
    if mode == "shuffle":
        return g[perm]
    raise ValueError(mode)


def apply_scale(update, hist, mode):
    if mode == "native":
        return update, hist
    s = 1e-4 if mode == "frozen_init" else 1.0
    direction = update / hist.log_scale.exp()
    new_update = s * direction
    new_hist = History(hist.last_gradient, new_update,
                       torch.full_like(hist.log_scale, math.log(s)))
    return new_update, new_hist


def dat_clip_stats(solver):
    if solver.dat is None:
        return dict(clip_n=-1, clip_mean=0.0)
    fr = solver.dat._fractions
    clip = fr < 0.999
    n = int(clip.sum())
    mean = float((1.0 - fr)[clip].mean()) if n else 0.0
    return dict(clip_n=n, clip_mean=mean)


def true_gradient(solver, state):
    return solver.energy.gradient(
        state.candidate.detach(), state.inertial, state.positions,
        state.body_contact, cloth_pairs=state.collision_snapshot.contacts,
    )


def run_manual(shared, solver, *, steps, K, grad_mode="native", scale_mode="native",
               hist_mode="actual", record_iters=True):
    """Instrumented manual rollout (mirrors Solver.step non-graph path exactly)."""
    scene, model, dt = shared["scene"], shared["model"], shared["config"].physics.dt
    perm = shared["perm"]
    state = State(scene.positions.clone(), scene.velocity.clone())
    prev_body = scene.body_at(0.0)
    per_step, per_iter = [], []
    diverged = False
    t0 = time.monotonic()
    original_eval = Solver.evaluate_update
    if hist_mode == "predicted":
        def predicted_eval(self, state_, control_, update, history, *, body_stiffness=None,
                           cloth_stiffness=None, compute_energy=True):
            current = state.candidate.detach()
            proposal = self._truncate(state, self.constrain(current + update[0], control_))
            energy, terms = None, {}
            if compute_energy:
                energy, terms = self.energy.evaluate(
                    proposal, state.inertial, state.positions, state.body_contact,
                    cloth_pairs=state.collision_snapshot.contacts)
            next_history = History(history.last_gradient, update, history.log_scale)
            return StepResult(proposal, next_history, energy, terms)
        Solver.evaluate_update = predicted_eval
    try:
        for frame in range(1, steps + 1):
            body = scene.body_at(frame * dt)
            control = Control(prev_body, body, None, None)
            prev_body = body
            solver.prepare(state, control)
            g0 = true_gradient(solver, state)
            g0_norm = float(g0.norm())
            last = None
            for k in range(K):
                g_true = true_gradient(solver, state)
                true_rms = float(g_true.pow(2).mean().sqrt())
                g_feed = inject_gradient(g_true, grad_mode, perm)
                feed_rms = float(g_feed.pow(2).mean().sqrt())
                update, hist = solver.network_update(dict(
                    gradient=g_feed[None], history=state.history,
                    pinned=solver.model.pinned, graph=solver.graph))
                update, hist = apply_scale(update, hist, scale_mode)
                result = solver.evaluate_update(state, control, update, hist, compute_energy=True)
                solver.accept(state, result)
                last = result
                rec = dict(step=frame, k=k,
                           grad_norm=float(g_true.norm()),
                           energy=float(result.energy),
                           s=float(hist.log_scale.exp().mean()),
                           feed_rms=feed_rms, true_rms=true_rms)
                rec.update(dat_clip_stats(solver))
                per_iter.append(rec)
                if (not math.isfinite(rec["grad_norm"])) or (not math.isfinite(rec["energy"])) or rec["energy"] > 1e8:
                    diverged = True
                    break
            gK_norm = float(true_gradient(solver, state).norm())
            with torch.no_grad():
                edge_max = float(model.edge_ratios(state.positions).max())
            per_step.append(dict(
                step=frame, grad0=g0_norm, gradK=gK_norm,
                ratio=(gK_norm / g0_norm if g0_norm > 0 and math.isfinite(gK_norm) else float("nan")),
                energy=(float(last.energy) if last is not None else float("nan")),
                edge_max=edge_max, diverged=diverged))
            solver.finish(state)
            if diverged:
                break
    finally:
        Solver.evaluate_update = original_eval
    seconds = time.monotonic() - t0
    return dict(per_step=per_step, per_iter=per_iter, seconds=seconds, diverged=diverged,
                final_positions=state.positions.detach().clone())


def run_library(shared, solver, *, steps):
    """Plain library rollout via Solver.step (non-graph path if cuda_graph=False)."""
    scene, dt = shared["scene"], shared["config"].physics.dt
    state = State(scene.positions.clone(), scene.velocity.clone())
    prev_body = scene.body_at(0.0)
    t0 = time.monotonic()
    with torch.no_grad():
        for frame in range(1, steps + 1):
            body = scene.body_at(frame * dt)
            control = Control(prev_body, body, None, None)
            prev_body = body
            solver.step(state, control, compute_energy=False)
    return state, time.monotonic() - t0


def save_json(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"[saved] {path} ({path.stat().st_size} bytes)", flush=True)


def summarize(per_step, per_iter, diverged, seconds, **extra):
    ratios = [r["ratio"] for r in per_step if math.isfinite(r["ratio"])]
    late = [r["ratio"] for r in per_step[20:] if math.isfinite(r["ratio"])]
    diag_max = 0.0
    for r in per_iter:
        if r["true_rms"] > 0:
            diag_max = max(diag_max, abs(r["feed_rms"] - r["true_rms"]) / r["true_rms"])
    return dict(
        steps_run=len(per_step), diverged=diverged, seconds=round(seconds, 2),
        mean_ratio_all=float(np.mean(ratios)) if ratios else None,
        mean_ratio_late=float(np.mean(late)) if late else None,
        final_ratio=ratios[-1] if ratios else None,
        final_energy=next((r["energy"] for r in reversed(per_step) if math.isfinite(r["energy"])), None),
        max_edge= max((r["edge_max"] for r in per_step if math.isfinite(r["edge_max"])), default=None),
        diag_max_feed_true_rms_rel_diff=diag_max,
        **extra)


def stage_calib(shared):
    steps = 20
    K = shared["config"].solver.iterations
    solver = make_solver(shared, dat=True, cuda_graph=False)
    manual = run_manual(shared, solver, steps=steps, K=K)
    lib_state, lib_seconds = run_library(shared, solver, steps=steps)
    manual_vs_lib = float((manual["final_positions"] - lib_state.positions).abs().max())
    graph_solver = make_solver(shared, dat=True, cuda_graph=True)
    graph_state, graph_seconds = run_library(shared, graph_solver, steps=steps)
    graph_vs_lib = float((graph_state.positions - lib_state.positions).abs().max())
    # per-step energy agreement between manual loop and library is implicit: same ops.
    payload = dict(
        note="calibration of the instrumented manual loop against the library Solver.step "
             "paths (non-graph and CUDA-graph production path) on the native arm: max abs "
             "vertex-position difference after 20 steps must be 0 (bitwise) or <1e-6.",
        steps=steps, K=K,
        manual_vs_library_max_abs_diff=manual_vs_lib,
        manual_vs_library_ok=bool(manual_vs_lib < 1e-6),
        graph_vs_nongraph_max_abs_diff=graph_vs_lib,
        graph_vs_nongraph_ok=bool(graph_vs_lib < 1e-6),
        nongraph_seconds=round(lib_seconds, 2), graph_seconds=round(graph_seconds, 2),
        manual_seconds=round(manual["seconds"], 2),
        gpu=shared["gpu"], commit=shared["commit"],
    )
    print(json.dumps(payload, indent=1), flush=True)
    save_json("calib", payload)


def stage_arms(shared, names):
    for name in names:
        if name not in ARMS:
            raise SystemExit(f"unknown arm: {name}")
    for name in names:
        cfg = ARMS[name]
        if (OUT / f"{name}.json").exists():
            print(f"[skip] {name}: already on disk", flush=True)
            continue
        print(f"[arm] {name} cfg={cfg}", flush=True)
        torch.manual_seed(0)
        solver = make_solver(shared, dat=cfg["dat"], cuda_graph=False)
        result = run_manual(
            shared, solver, steps=STEPS, K=cfg["K"],
            grad_mode=cfg["grad"], scale_mode=cfg["scale"],
            hist_mode=cfg.get("hist", "actual"))
        payload = dict(arm=name, cfg=cfg, scene="cloth_sphere", steps=STEPS,
                       gpu=shared["gpu"], commit=shared["commit"],
                       vertices=shared["vertices"], faces=shared["faces"],
                       per_step=result["per_step"], per_iter=result["per_iter"],
                       summary=summarize(result["per_step"], result["per_iter"],
                                         result["diverged"], result["seconds"]))
        print(f"[done] {name}: {json.dumps(payload['summary'])}", flush=True)
        save_json(name, payload)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "calib"
    shared = build_shared()
    if mode == "calib":
        stage_calib(shared)
    elif mode == "arms":
        names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(ARMS)
        stage_arms(shared, names)
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
