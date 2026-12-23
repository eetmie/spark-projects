#!/usr/bin/env bash
# pi05_base params (public bucket, no login) through plain HTTPS, resumable.
set -euo pipefail
source ~/pi05-sim/env.sh
D=$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base; mkdir -p $D
python3 - "$D" <<"PY"
import json, sys, urllib.request, urllib.parse, pathlib, concurrent.futures as cf, base64, hashlib, time
root = pathlib.Path(sys.argv[1]); prefix = "checkpoints/pi05_base/"
items, tok = [], None
while True:
    q = {"prefix": prefix, "fields": "nextPageToken,items(name,size,md5Hash)"}
    if tok: q["pageToken"] = tok
    r = json.load(urllib.request.urlopen("https://storage.googleapis.com/storage/v1/b/openpi-assets/o?" + urllib.parse.urlencode(q)))
    items += r.get("items", []); tok = r.get("nextPageToken")
    if not tok: break
print(len(items), "objects", sum(int(i["size"]) for i in items) / 1e9, "GB", flush=True)
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 23), b""): h.update(b)
    return base64.b64encode(h.digest()).decode()
def get(i):
    rel = i["name"][len(prefix):]
    if not rel or rel.endswith("/"): return
    out = root / rel; out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == int(i["size"]): return
    part = out.with_name(out.name + ".part")
    for attempt in range(20):
        have = part.stat().st_size if part.exists() else 0
        if have == int(i["size"]): break
        req = urllib.request.Request("https://storage.googleapis.com/openpi-assets/" + urllib.parse.quote(i["name"]))
        if have: req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if have else "wb") as f:
                while b := r.read(1 << 22): f.write(b)
        except Exception as e:
            print("retry", rel, e, flush=True); time.sleep(3)
    if int(i["size"]) == 0: part.touch()
    if "md5Hash" in i and md5(part) != i["md5Hash"]: part.unlink(); raise SystemExit("md5 " + rel)
    part.rename(out)
with cf.ThreadPoolExecutor(8) as ex: list(ex.map(get, items))
print("BASE-DONE", flush=True)
PY
mkdir -p $OPENPI_DATA_HOME/big_vision
curl -sSfL -o $OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
ls -la $OPENPI_DATA_HOME/big_vision; echo ALL-DONE
