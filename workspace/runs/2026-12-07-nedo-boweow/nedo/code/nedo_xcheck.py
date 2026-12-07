"""Cross-check: does turning DAT off actually leak intersections on cloth_sphere?

Reruns native (DAT on) and datoff15 (DAT off) via the plain library path and
probes the broad-phase detector at eps=1e-5 m at checkpoint steps. A pair count
>0 means touching/intersecting primitive pairs are present in the state.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/content")
import torch  # noqa: E402

import nedo_probe as P  # noqa: E402
from nedo.state import Control, State  # noqa: E402

OUT = Path("/content/out")
CHECKPOINTS = {40, 80, 120, 160}
STEPS = 160
K = 15


def count_pairs(solver, positions, eps):
    with torch.no_grad():
        contacts = solver.detector.detect(positions.detach(), eps, capture=False)
    return int(contacts.vertex_ids.numel()), int(contacts.edge_a.numel())


def rollout(shared, dat, eps=1e-5):
    scene, config, model = shared["scene"], shared["config"], shared["model"]
    solver = P.make_solver(shared, dat=dat, cuda_graph=False)
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    prev_body = scene.body_at(0.0)
    marks = {}
    with torch.no_grad():
        for frame in range(1, STEPS + 1):
            body = scene.body_at(frame * dt)
            solver.step(state, Control(prev_body, body, None, None), compute_energy=False)
            prev_body = body
            if frame in CHECKPOINTS:
                vt, ee = count_pairs(solver, state.positions, eps)
                marks[frame] = dict(vt_eps=vt, ee_eps=ee,
                                    edge_max=float(model.edge_ratios(state.positions).max()))
                print(f"[{'DAT on ' if dat else 'DAT off'}] step {frame}: vt={vt} ee={ee} "
                      f"edge_max={marks[frame]['edge_max']:.3f}", flush=True)
    return marks


def main():
    shared = P.build_shared()
    payload = dict(scene="cloth_sphere", steps=STEPS, K=K, eps=1e-5,
                   note="vt/ee = detector candidate primitive pairs at eps=1e-5 m "
                        "(proxy for touching/intersecting pairs); paper Table 1 counts "
                        "exact intersecting triangle pairs per frame",
                   gpu=shared["gpu"], commit=shared["commit"],
                   dat_on=rollout(shared, dat=True),
                   dat_off=rollout(shared, dat=False))
    P.save_json("xcheck_dat", payload)
    print("XCHECK DONE", flush=True)


if __name__ == "__main__":
    main()
