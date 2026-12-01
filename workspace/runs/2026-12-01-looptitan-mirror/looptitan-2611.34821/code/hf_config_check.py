"""Check the published Hugging Face checkpoint configs against the phase-1 recipes.

Looped  1.3B-A0.2B-Muon  <-> recipes/phase1/m3-muon.json  (looped MoE)
Unrolled 1.3B-A0.2B-Muon <-> recipes/phase1/m4-muon.json  (non-revisit control)

Compares the nested `model_config` of each config.json (cached in code/hf_configs/,
re-fetched if missing) against the recipe's model block, field by field.
Run:  code/probe-venv/bin/python code/hf_config_check.py
"""
import json
import subprocess
from pathlib import Path

WS = Path(__file__).resolve().parents[4]
REPO = WS / "code/LoopTitan"
CACHE = WS / "code/hf_configs"
PAIRS = [
    ("NaturalScale/LoopTitan-Looped-1.3B-A0.2B-Muon", "recipes/phase1/m3-muon.json"),
    ("NaturalScale/LoopTitan-Unrolled-1.3B-A0.2B-Muon", "recipes/phase1/m4-muon.json"),
]
FIELDS = ["dim", "hidden_dim", "num_cells", "num_visits", "num_experts", "top_k",
          "num_heads", "num_kv_heads", "residual_scale", "prefix_cells", "suffix_cells",
          "order", "max_seq_len", "vocab_size", "rms_eps", "init_std", "memory_scale"]


def fetch(repo_id: str, dest: Path) -> None:
    url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
    subprocess.run(["curl", "-sL", "--max-time", "60", url, "-o", str(dest)], check=True)


def main() -> None:
    CACHE.mkdir(exist_ok=True)
    all_ok = True
    for repo_id, recipe_rel in PAIRS:
        name = repo_id.split("/")[-1]
        cfg_path = CACHE / f"hf_{name.split('-')[1]}.json"  # Looped / Unrolled
        if not cfg_path.exists():
            fetch(repo_id, cfg_path)
        cfg = json.loads(cfg_path.read_text())["model_config"]
        recipe = json.loads((REPO / recipe_rel).read_text())["model"]
        diffs = {k: (cfg.get(k), recipe.get(k)) for k in FIELDS if cfg.get(k) != recipe.get(k)}
        # nested core block (expert split + residual scale of revisited cells)
        core_cfg = cfg.get("core", {})
        core_rec = recipe.get("core", {})
        core_keys = ["hidden_dim", "num_experts", "top_k", "residual_scale", "always_on_hidden_dim"]
        core_diffs = {k: (core_cfg.get(k), core_rec.get(k)) for k in core_keys
                      if core_cfg.get(k) != core_rec.get(k)}
        ok = not diffs and not core_diffs
        all_ok &= ok
        print(f"{name}  vs  {recipe_rel}:  {'MATCH' if ok else 'MISMATCH'}")
        for k, (a, b) in {**diffs, **{f'core.{k}': v for k, v in core_diffs.items()}}.items():
            print(f"   {k}: hf={a}  recipe={b}")
        print(f"   hf: dim={cfg.get('dim')} cells={cfg.get('num_cells')} visits={cfg.get('num_visits')} "
              f"experts={cfg.get('num_experts')} core={core_cfg}")
    print("HF CONFIG CHECK", "PASS" if all_ok else "FAIL")


if __name__ == "__main__":
    main()
