"""Q3 v2: isolate_digits vs N0 semantics, via vocab equivalence.

_code auto_min_count(n_bytes=2 MiB, K=50000) = 6 (verified). If isolate_digits
did not change the byte count feeding the auto rule, then training with
min_count='auto' must produce the exact same tokenizer as min_count=6, with
isolate_digits on and off alike.
"""
from bytepiece import Trainer

data = open('code/mincount-data/train.txt', 'rb').read()[:2 * 1024 * 1024]
text = data.decode('utf-8', errors='replace')
docs = [d for d in text.split('\n') if d]
print('bytes:', len(data), 'docs:', len(docs))

def train(mc, isolate):
    tok = Trainer(max_vocab_size=50000, min_count=mc, isolate_digits=isolate)\
        .train(docs, workers=8, verbose=False)
    return tok.to_bytes(), tok.vocab_size

A, va = train('auto', False)
B, vb = train(6, False)
C, vc = train('auto', True)
D, vd = train(6, True)
print(f'isolate_digits=False: vocab(auto)={va} vocab(m=6)={vb}  identical={A == B}')
print(f'isolate_digits=True : vocab(auto)={vc} vocab(m=6)={vd}  identical={C == D}')
print(f'(isolate does change candidates: isolate-on vs off identical={A == C})')
