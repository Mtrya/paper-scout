import subprocess, re, os
os.chdir("/content/peel_audit")
u = "https://www.dropbox.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&dl=1"
# 1) grep the page for any URL containing the filename
html = subprocess.run(["curl", "-sL", u], capture_output=True, text=True).stdout
hits = [m for m in re.findall(r'"(https?://[^"]{10,300})"', html) if "part-aa" in m or "apple.tar" in m]
print("filename-url hits:", len(hits))
for h in hits[:5]:
    print("  ", h[:200])
# 2) cookie jar double GET
subprocess.run(["curl", "-s", "-c", "jar.txt", "-L", "-o", "first.html", u], capture_output=True)
r = subprocess.run(["curl", "-s", "-b", "jar.txt", "-L", "-r", "0-63", "-o", "second.bin", u],
                   capture_output=True)
data = open("second.bin", "rb").read()
print("cookie-2nd-GET bytes:", len(data), "head:", data[:8].hex())
# 3) full browser-ish headers
hdr = ["-H", "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
       "-H", "Accept-Language: en-US,en;q=0.9", "-H", "Upgrade-Insecure-Requests: 1"]
r2 = subprocess.run(["curl", "-s", "-b", "jar.txt", "-L", "--http1.1", "-A",
                     "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                     *hdr, "-r", "0-63", "-o", "third.bin", u], capture_output=True)
data2 = open("third.bin", "rb").read()
print("browser-hdr bytes:", len(data2), "head:", data2[:8].hex())
