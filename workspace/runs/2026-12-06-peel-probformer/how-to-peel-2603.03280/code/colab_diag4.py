import subprocess
variants = {
 "www_dl1_ua": "https://www.dropbox.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&dl=1",
 "www_raw1": "https://www.dropbox.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&raw=1",
 "dl_raw1": "https://dl.dropboxusercontent.com/scl/fi/90mvjwv77bvihcdxsh0d3/apple.tar.part-aa?rlkey=kyb3ep433jdqseqqfc4uao0z7&raw=1",
 "folder_zip": "https://www.dropbox.com/scl/fo/84cdwlodyfrdqh8rz5o19/ADf2olooDpjAYTBjsYGNfZk?rlkey=0vhe0c0glws3nwnzkdroazjj8&dl=1",
}
ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
for tag, u in variants.items():
    r = subprocess.run(["curl", "-sL", "--max-time", "60", "-A", ua, "-r", "0-63", u],
                       capture_output=True)
    head = r.stdout[:8].hex()
    print(f"{tag}: bytes={len(r.stdout)} head={head}")
