"""Q1 main sweep: fix K, scan min_count around m*, measure final vocab size,
held-out BPB and training time. BytePiece 0.9.2 (PyPI wheel), boundary
calibration on (default), order=6 (default), zh-wiki 56.7 MB train / 6.3 MB eval.
"""
import json, math, time
from bytepiece import Trainer

train_text = open('code/mincount-data/train.txt', 'rb').read().decode('utf-8', errors='replace')
eval_text = open('code/mincount-data/eval.txt', 'rb').read().decode('utf-8', errors='replace')
docs = [d for d in train_text.split('\n') if d]
eval_bytes = len(eval_text.encode('utf-8'))
N = len(train_text.encode('utf-8'))
print(f'N={N} bytes, docs={len(docs)}, eval_bytes={eval_bytes}', flush=True)


def run(K, m):
    t0 = time.perf_counter()
    tok = Trainer(max_vocab_size=K, min_count=m).train(docs, workers=16, verbose=False)
    dt = time.perf_counter() - t0
    ids = tok.encode(eval_text)
    bits = 0.0
    for p in tok.ids_to_pieces(ids):
        bits -= tok.piece_score(p)
    bpb = bits / math.log(2) / eval_bytes
    return dict(K=K, m=m, train_s=round(dt, 2), vocab=int(tok.vocab_size), eval_bpb=round(bpb, 5))


out = []
for K, grid in [(50000, [1, 2, 4, 8, 16, 32, 34, 64, 128, 256]),
                (10000, [19, 75, 300]),
                (200000, [4, 17, 68])]:
    ms = round(max(2.0, math.sqrt(N / K)))
    print(f'== K={K}: m*={ms} ==', flush=True)
    for m in grid:
        r = run(K, m)
        r['m_over_mstar'] = round(m / ms, 4)
        out.append(r)
        print(f"m={m:>4} (m/m*={r['m_over_mstar']:.3f}): vocab={r['vocab']:>6}  "
              f"BPB={r['eval_bpb']:.5f}  train={r['train_s']:.1f}s", flush=True)

json.dump(dict(N=N, eval_bytes=eval_bytes, m_star_by_K={str(K): round(max(2.0, math.sqrt(N / K))) for K in (50000, 10000, 200000)},
               results=out),
          open('code/mincount-probe/results_q1_sweep.json', 'w'), indent=1)
print('saved results_q1_sweep.json')
