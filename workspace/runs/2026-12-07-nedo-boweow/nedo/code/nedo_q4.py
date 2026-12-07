"""Q4: official two-layers scene vs paper Table 1 (needs the examples data pack).

  colab exec -s <session> -f nedo_q4.py

Downloads the 308 MB nedo-examples pack (once), then runs the official
two-layers scene (23.1K vertices / 45.4K triangles, h=1/300 s) with the
released checkpoint at K=5 and K=20, measuring wall-clock effective FPS
(60 Hz rendering target => 1 frame = 5 steps), a narrow-phase intersection
proxy (detector candidate pairs at eps=1e-5 m), edge-stretch health, and
body-penetration depth. Paper reference (RTX 4090): K=5 -> 64.98 eff-FPS,
0 intersections; K=20 -> 28.40 eff-FPS, 0 intersections.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/content")
import torch  # noqa: E402
import nedo_probe as P  # noqa: E402
from nedo.state import Control, State  # noqa: E402

ZIP_URL = ("https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/"
           "AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=1")
DATA = Path("/content/nedo-examples")
OUT = Path("/content/out")
CONFIG = Path("/content/nedo/examples/configs/two-layers.yaml")
STEPS = 150


def ensure_data():
    import shutil
    import zipfile
    if (DATA / "two-layers").exists():
        print("[data] examples pack already present", flush=True)
        return
    if not Path("/content/examples.zip").exists():
        print("[data] downloading nedo-examples (308 MB)...", flush=True)
        subprocess.run(["wget", "-q", ZIP_URL, "-O", "/content/examples.zip"], check=True)
    shutil.rmtree("/content/ziproot", ignore_errors=True)
    with zipfile.ZipFile("/content/examples.zip") as z:
        z.extractall("/content/ziproot")
    # Dropbox folder zips may nest the real archive one level deep (zip inside zip).
    for inner in Path("/content/ziproot").rglob("*.zip"):
        with zipfile.ZipFile(inner) as z:
            z.extractall("/content/ziproot")
    # normalize: find the directory holding the two-layers scene and expose it as /content/nedo-examples
    if not DATA.exists():
        for candidate in Path("/content/ziproot").rglob("two-layers"):
            if candidate.is_dir():
                candidate.parent.rename(DATA)
                break
    assert (DATA / "two-layers").exists(), "two-layers data not found after unzip"
    print("[data] ready:", sorted(p.name for p in DATA.iterdir())[:8], flush=True)


def intersection_proxy(solver, positions):
    with torch.no_grad():
        contacts = solver.detector.detect(positions.detach(), 1e-5, capture=False)
        vt = int(contacts.vertex_ids.numel())
        ee = int(contacts.edge_a.numel())
    return vt, ee


def body_depth_mm(solver, positions, body):
    if solver.body_query is None:
        return None
    with torch.no_grad():
        contact = solver.body_query.query(positions, body)
        gap = ((positions[:, None] - contact.collision_points) * contact.collision_normals).sum(-1)
        return float((-gap).clamp_min(0).max() * 1000)


def run(name, shared, K):
    device = shared["device"]
    scene, config, model = shared["scene"], shared["config"], shared["model"]
    solver = P.make_solver(shared, dat=True, cuda_graph=False)
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    prev_body = scene.body_at(0.0)
    per_step = []
    diverged = False
    torch.cuda.synchronize()
    t0 = time.monotonic()
    with torch.no_grad():
        for frame in range(1, STEPS + 1):
            body = scene.body_at(frame * dt)
            solver.step(state, Control(prev_body, body, None, None), compute_energy=False)
            prev_body = body
            if frame % 10 == 0 or frame == STEPS:
                torch.cuda.synchronize()
                vt, ee = intersection_proxy(solver, state.positions)
                per_step.append(dict(
                    step=frame, vt_eps=vt, ee_eps=ee,
                    edge_max=float(model.edge_ratios(state.positions).max()),
                    body_depth_mm=body_depth_mm(solver, state.positions, body)))
                if not math.isfinite(per_step[-1]["edge_max"]):
                    diverged = True
                    break
    torch.cuda.synchronize()
    seconds = time.monotonic() - t0
    sim_seconds = STEPS * dt
    eff_fps = sim_seconds / seconds * 60.0  # 60 Hz rendering target
    payload = dict(
        arm=name, scene="two-layers", K=K, steps=STEPS, dt=dt,
        gpu=shared["gpu"], commit=shared["commit"],
        vertices=shared["vertices"], faces=shared["faces"],
        wall_seconds=round(seconds, 2), simulated_seconds=round(sim_seconds, 3),
        eff_fps_60hz=round(eff_fps, 2),
        intersection_proxy_note="detector candidate VT/EE pairs at eps=1e-5 m (proxy for intersecting/touching pairs; "
                                "paper Table 1 counts exact intersecting triangle pairs per frame)",
        per_step=per_step, diverged=diverged,
        final=per_step[-1] if per_step else None,
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "per_step"}, indent=1), flush=True)
    P.save_json(name, payload)


def main():
    ensure_data()
    shared = P.build_shared(CONFIG)
    run("q4_two_layers_k5", shared, 5)
    run("q4_two_layers_k20", shared, 20)
    print("Q4 DONE", flush=True)


if __name__ == "__main__":
    main()
