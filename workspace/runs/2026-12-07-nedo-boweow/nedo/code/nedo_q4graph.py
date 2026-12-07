"""Q4 addendum: two-layers K=5 with the production CUDA-graph path (paper-comparable timing)."""
import json, math, sys, time
from pathlib import Path
sys.path.insert(0, "/content")
import torch
import nedo_probe as P
from nedo.state import Control, State

OUT = Path("/content/out")
STEPS = 150

def main():
    shared = P.build_shared(P.Path("/content/nedo/examples/configs/two-layers.yaml"))
    scene, config, model = shared["scene"], shared["config"], shared["model"]
    solver = P.make_solver(shared, dat=True, cuda_graph=True)
    state = State(scene.positions.clone(), scene.velocity.clone())
    dt = config.physics.dt
    prev_body = scene.body_at(0.0)
    diverged = False
    torch.cuda.synchronize()
    t0 = time.monotonic()
    with torch.no_grad():
        for frame in range(1, STEPS + 1):
            body = scene.body_at(frame * dt)
            solver.step(state, Control(prev_body, body, None, None), compute_energy=False)
            prev_body = body
            if not math.isfinite(float(model.edge_ratios(state.positions).max())):
                diverged = True
                break
    torch.cuda.synchronize()
    seconds = time.monotonic() - t0
    contacts = solver.detector.detect(state.positions.detach(), 1e-5, capture=False)
    payload = dict(arm="q4_two_layers_k5_graph", K=5, steps=STEPS, cuda_graph=True,
                   gpu=shared["gpu"], wall_seconds=round(seconds, 2),
                   eff_fps_60hz=round(STEPS * dt / seconds * 60.0, 2),
                   vt_eps=int(contacts.vertex_ids.numel()), ee_eps=int(contacts.edge_a.numel()),
                   edge_max=float(model.edge_ratios(state.positions).max()), diverged=diverged)
    print(json.dumps(payload, indent=1), flush=True)
    P.save_json("q4_two_layers_k5_graph", payload)
    print("Q4GRAPH DONE", flush=True)

main()
