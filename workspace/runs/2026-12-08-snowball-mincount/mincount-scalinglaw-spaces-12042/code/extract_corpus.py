import pyarrow.parquet as pq

pf = pq.ParquetFile('code/mincount-data/zhwiki-00002.parquet')
texts, total = [], 0
LIMIT = 60 * 1024 * 1024
for batch in pf.iter_batches(batch_size=1000, columns=['text']):
    for t in batch.column(0).to_pylist():
        t = t.strip()
        if len(t) < 200:
            continue
        texts.append(t)
        total += len(t.encode('utf-8'))
    if total >= LIMIT:
        break
corpus = '\n'.join(texts).encode('utf-8')
print('total bytes:', len(corpus), 'docs:', len(texts))
cut = int(len(corpus) * 0.9)
while corpus[cut:cut + 1] != b'\n':
    cut += 1
train, ev = corpus[:cut], corpus[cut:]
open('code/mincount-data/train.txt', 'wb').write(train)
open('code/mincount-data/eval.txt', 'wb').write(ev)
print('train bytes:', len(train), 'eval bytes:', len(ev))
