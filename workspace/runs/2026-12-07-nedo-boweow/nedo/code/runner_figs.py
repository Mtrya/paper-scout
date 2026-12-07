import subprocess, sys
subprocess.run([sys.executable, "/content/nedo_plots.py"], check=True)
subprocess.run([sys.executable, "/content/nedo_mpm_diagram.py"], check=True)
print('RUNNER DONE: runner_figs.py', flush=True)
