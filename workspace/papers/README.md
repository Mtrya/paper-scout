# papers/

Tracked markdown cache of downloaded papers and research articles — the reading agent's local paper bank.

Each paper is filed in exactly one canonical research-area folder (kebab-case; reuse an existing folder instead of creating singular or synonym variants like `world-model/`, `wam/`, `llm-agents/`, or `linear-attention/`):

- `world-models/` — world models, world-action models (WAM), and video/4D world simulators
- `vla/` — Vision-Language-Action policies and embodied foundation models
- `robotics/` — manipulation, dexterity, embodied datasets, simulators, and benchmarks
- `control/` — humanoid whole-body control, motion generation, and reactive/optimal control
- `perception/` — computer vision, spatial understanding, and visual representation probing
- `agents/` — LLM/VLM/GUI/embodied agents, harnesses, reasoning, RL, and post-training/distillation
- `architectures/` — sequence models, linear attention, SSMs, memory mechanisms, multimodal architectures, and optimizers
- `systems/` — hardware, GPU/accelerator profiling, kernels, and inference/runtime systems

Files lead with a human-readable slug from the paper title and keep the arXiv/HF/blog id as a suffix: `papers/<area>/<title-slug>-<id>.md` — e.g. `papers/vla/robosemanticbench-2606.02277.md`.
