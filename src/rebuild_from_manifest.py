"""Rebuild data/raw + data/clean for exactly the images listed in data/splits.csv.

Faster alternative to collect_online.py + clean.py + label_check.py when you only need to
reproduce the published experiments: every split image is re-downloaded from the URL
recorded in data/manifest.csv and converted exactly like clean.py does
(EXIF-transposed RGB, longest side <= 512, JPEG quality 92).

    python src/rebuild_from_manifest.py
"""
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import pandas as pd
import requests
from PIL import Image, ImageOps
from config import ROOT, MANIFEST_CSV, SPLIT_CSV

HEADERS = {"User-Agent": "EcoScanAI-student-project/1.0 (university ML course; python-requests)"}
MAX_SIDE = 512


def fetch(url, tries=6):
    wait = 2.0
    for _ in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(float(r.headers.get("Retry-After", wait))); wait *= 2; continue
            return None
        except requests.RequestException:
            time.sleep(wait); wait *= 2
    return None


def job(row):
    raw, clean = ROOT / row.file, ROOT / row.path
    if clean.exists():
        return "skip"
    data = raw.read_bytes() if raw.exists() else fetch(row.download_url)
    if data is None:
        return "fail"
    raw.parent.mkdir(parents=True, exist_ok=True); raw.write_bytes(data)
    im = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    clean.parent.mkdir(parents=True, exist_ok=True); im.save(clean, quality=92)
    return "ok"


def main():
    m = pd.read_csv(MANIFEST_CSV)
    m["key"] = m["class"] + "/" + m.file.str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0]
    s = pd.read_csv(SPLIT_CSV)
    s["key"] = s.label + "/" + s.path.str.rsplit("/", n=1).str[-1].str[:-4]
    rows = s.merge(m[["key", "file", "download_url"]], on="key", how="left")
    assert rows.download_url.notna().all(), "split image without manifest entry"
    with ThreadPoolExecutor(10) as ex:
        res = list(ex.map(job, rows.itertuples()))
    print({k: res.count(k) for k in set(res)})
    failed = [r.path for r, x in zip(rows.itertuples(), res) if x == "fail"]
    if failed:
        print("failed:", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
