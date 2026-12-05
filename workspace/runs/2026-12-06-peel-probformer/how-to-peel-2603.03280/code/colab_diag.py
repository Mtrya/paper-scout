import os, subprocess, glob
os.chdir("/content/peel_audit")
for f in sorted(glob.glob("apple.tar.part-*")):
    print(f, os.path.getsize(f), "bytes")
    with open(f, "rb") as fh:
        head = fh.read(120)
    print("  head:", head[:80])
print(subprocess.run(["curl", "-sIL", 
  "https://www.dropbox.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&dl=1"],
  capture_output=True, text=True).stdout[:1500])
