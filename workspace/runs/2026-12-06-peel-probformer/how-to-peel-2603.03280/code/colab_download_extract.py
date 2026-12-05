# Colab audit stage 1: download apple dataset parts (Dropbox), concatenate,
# stream-decompress (zstd) and extract ONLY per-frame pkls + label CSVs.
# Designed to degrade gracefully: whatever parts arrived by the deadline get used.

import os, sys, glob, time, json, subprocess
from pathlib import Path

WORK = Path("/content/peel_audit")
WORK.mkdir(exist_ok=True)
os.chdir(WORK)
t0 = time.time()

LINKS = [
    ("aa", "https://www.dropbox.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&dl=1"),
    ("ab", "https://www.dropbox.com/scl/fi/ggsadxg0gono47yclrrlm/apple.tar.part-ab?rlkey=lesd2ryy1ou7bw9c22bs89xcu&dl=1"),
    ("ac", "https://www.dropbox.com/scl/fi/d462stkoxe1nv6jaxggih/apple.tar.part-ac?rlkey=ahzf1k1eglzw6ga6nloio85es&dl=1"),
]
DOWNLOAD_DEADLINE_S = 1500  # 25 min for the download phase

procs = {k: subprocess.Popen(["curl", "-sL", "--retry", "2", "-o", f"apple.tar.part-{k}", u])
         for k, u in LINKS}
done = set()
while time.time() - t0 < DOWNLOAD_DEADLINE_S:
    for k, p in list(procs.items()):
        if k not in done and p.poll() is not None:
            done.add(k)
            sz = os.path.getsize(f"apple.tar.part-{k}") / 1e9
            print(f"[dl] part-{k} done: {sz:.2f} GB  (t={time.time()-t0:.0f}s)", flush=True)
    if len(done) == len(LINKS):
        break
    time.sleep(15)
for k, p in procs.items():
    if k not in done and p.poll() is None:
        p.kill()
        print(f"[dl] part-{k} KILLED at deadline", flush=True)

parts = [f"apple.tar.part-{k}" for k in ("aa", "ab", "ac") if os.path.exists(f"apple.tar.part-{k}") and os.path.getsize(f"apple.tar.part-{k}") > 0]
# keep a contiguous prefix only (aa, aa+ab, or aa+ab+ac) — tar stream must be in order
contig = []
for k in ("aa", "ab", "ac"):
    f = f"apple.tar.part-{k}"
    if f in parts:
        contig.append(f)
    else:
        break
parts = contig
print(f"[dl] using parts: {parts}", flush=True)
if not parts:
    print("[dl] FATAL: no parts downloaded", flush=True)
    sys.exit(1)

# stream: concatenated parts -> zstd -> tar ; extract only pkls and label csvs
class Cat:
    def __init__(self, paths):
        self.paths = paths; self.i = 0; self.f = open(paths[0], "rb"); self.bytes = 0
    def read(self, n):
        while True:
            b = self.f.read(n)
            if b:
                self.bytes += len(b)
                return b
            self.i += 1
            if self.i >= len(self.paths):
                return b""
            self.f = open(self.paths[self.i], "rb")

import zstandard as zstd
import tarfile

reader = zstd.ZstdDecompressor().stream_reader(Cat(parts))
tf = tarfile.open(fileobj=reader, mode="r|")
n_pkl = n_csv = n_skip = 0
t_last = time.time()
cat_src = reader._source if hasattr(reader, "_source") else None
try:
    for m in tf:
        name = m.name
        base = os.path.basename(name)
        keep = (base.startswith("label") and base.endswith(".csv")) or \
               (base.startswith("data_") and base.endswith(".pkl"))
        if not keep:
            n_skip += 1
            continue
        dst = WORK / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tf.extractfile(m) as src, open(dst, "wb") as out:
            out.write(src.read())
        if base.endswith(".pkl"):
            n_pkl += 1
        else:
            n_csv += 1
        if n_pkl % 2000 == 0 and n_pkl > 0 and time.time() - t_last > 20:
            gb = cat_src.bytes / 1e9 if cat_src else -1
            print(f"[ex] pkls={n_pkl} csvs={n_csv} skipped={n_skip} read={gb:.1f}GB t={time.time()-t0:.0f}s", flush=True)
            t_last = time.time()
except Exception as e:
    print(f"[ex] stream ended/err: {type(e).__name__}: {e}", flush=True)

print(f"[ex] DONE pkls={n_pkl} csvs={n_csv} skipped={n_skip} elapsed={time.time()-t0:.0f}s", flush=True)
for p in parts:
    try: os.remove(p)
    except OSError: pass
meta = {"parts": parts, "n_pkl": n_pkl, "n_csv": n_csv, "elapsed_s": time.time() - t0}
(WORK / "extract_meta.json").write_text(json.dumps(meta))
print("[ex] meta saved", flush=True)
