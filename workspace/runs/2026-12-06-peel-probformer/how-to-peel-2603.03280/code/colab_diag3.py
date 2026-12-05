import subprocess, re
u = "https://www.dropbox.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&dl=1"
html = subprocess.run(["curl", "-sL", u], capture_output=True, text=True).stdout
print("len", len(html))
pats = re.findall(r'https://[^\s"\'<>]*(?:dropboxusercontent|dl-web|content)[^\s"\'<>]*', html)
for p in sorted(set(pats))[:20]:
    print("URL:", p[:160])
m = re.findall(r'href="([^"]*download[^"]*)"', html)
for p in sorted(set(m))[:10]:
    print("HREF:", p[:160])
m2 = re.findall(r'(https://uc[a-z0-9.\-]*\.dropbox\.com[^\s"\'<>]*)', html)
for p in sorted(set(m2))[:10]:
    print("UC:", p[:160])
