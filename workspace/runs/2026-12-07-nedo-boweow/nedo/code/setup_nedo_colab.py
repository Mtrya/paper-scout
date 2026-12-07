"""One-shot environment setup for the NeDO probes on a fresh Colab GPU VM.

Run via:  colab exec -s <session> -f setup_nedo_colab.py
Installs the only packages the official repo needs beyond Colab's preinstalled
torch/numpy/scipy, clones the official repository, and sanity-checks the GPU.
"""
import subprocess
import sys

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh(f"{sys.executable} -m pip install -q warp-lang==1.18.0 trimesh==5.1.1 pyyaml")
sh("git clone --depth 1 https://github.com/zhojyu/nedo /content/nedo")
sh("ls /content/nedo/checkpoints")
import torch  # noqa: E402
print("torch", torch.__version__, "cuda?", torch.cuda.is_available(),
      "device:", torch.cuda.get_device_name(0), flush=True)
import warp as wp  # noqa: E402
wp.init()
print("warp", wp.config.version, "ok", flush=True)
print("SETUP DONE", flush=True)
