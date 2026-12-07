import subprocess, sys
subprocess.run([sys.executable, "/content/nedo_probe.py", "arms", "native,grad_zero,grad_const,grad_shuffle,scale_frozen_init,scale_fixed_1,k05,k10,k20,k30,datoff15,datoff30,hist_predicted"], check=True)
print('RUNNER DONE: runner_arms.py', flush=True)
