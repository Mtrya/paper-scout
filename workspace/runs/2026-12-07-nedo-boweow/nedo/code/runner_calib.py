import subprocess, sys
subprocess.run([sys.executable, "/content/nedo_probe.py", "calib"], check=True)
print('RUNNER DONE: runner_calib.py', flush=True)
