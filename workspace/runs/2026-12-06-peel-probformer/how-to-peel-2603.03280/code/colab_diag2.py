import subprocess
base = "https://dl.dropboxusercontent.com/scl/fi/{fid}/apple.tar.part-{k}?rlkey={rl}&dl=1"
links = [
 ("aa", "90mvjwv77bvihcdxsh0d3", "kyb3ep433jdqseqqfc4uao0z7"),
 ("ab", "ggsadxg0gono47yclrrlm", "lesd2ryy1ou7bw9c22bs89xcu"),
 ("ac", "d462stkoxe1nv6jaxggih", "ahzf1k1eglzw6ga6nloio85es"),
]
for k, fid, rl in links:
    u = base.format(fid=fid, k=k, rl=rl)
    r = subprocess.run(["curl", "-s", "-r", "0-63", u], capture_output=True)
    print(k, r.status_code if hasattr(r, "status_code") else "", len(r.stdout), r.stdout[:16].hex())
