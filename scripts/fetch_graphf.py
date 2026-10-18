"""Download the Graph-F split (images, masks, split manifest) without Kaggle credentials.

Source: output of the public notebook https://www.kaggle.com/code/aadiparakh/graphpcb, which
materialises the official GraphPCB train/test folders (115/47) from irislan/graphpcb (MIT).

Usage:
    python scripts/fetch_graphf.py --out /content/graphf_raw
    python scripts/graphf_masks_to_voc.py --root /content/graphf_raw/Graph-F_split --out <dest> --copy_images
"""
import argparse, json, os, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://www.kaggle.com/api/v1/kernels/output?userName=aadiparakh&kernelSlug=graphpcb"


def list_files():
    files, token = [], None
    while True:
        with urllib.request.urlopen(API + (f"&pageToken={token}" if token else "")) as r:
            page = json.load(r)
        files += page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    wanted = [f for f in list_files() if f["fileName"].endswith(".json")
              or "/images/" in f["fileName"] or "/masks/" in f["fileName"]]

    def get(f):
        dst = out / f["fileName"]
        if dst.exists() and dst.stat().st_size > 0:
            return dst.stat().st_size
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        urllib.request.urlretrieve(f["url"], tmp)
        os.replace(tmp, dst)
        return dst.stat().st_size

    with ThreadPoolExecutor(args.workers) as ex:
        total = sum(ex.map(get, wanted))
    manifest = json.load(open(out / "Graph-F_split" / "graph_f_splits.json"))
    print(f"{len(wanted)} files, {total / 1e9:.2f} GB -> {out / 'Graph-F_split'} "
          f"(split_source={manifest['split_source']}, train={len(manifest['train'])}, test={len(manifest['test'])})")


if __name__ == "__main__":
    main()
