#!/usr/bin/env python3
"""Verify images, dedupe by hash, split 80/20 into data/dataset/{train,val}/<class>/.
Run with the venv python (needs Pillow). Writes dataset_report.md"""
import hashlib, os, random, shutil
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
OUT = os.path.join(BASE, "data", "dataset")
SEED = 42

def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    lines = ["# Doordristi dataset report", "",
             "Source: iNaturalist research-grade observations, CC-licensed photos only.", ""]
    total_train = total_val = 0
    for cls in sorted(os.listdir(RAW)):
        cdir = os.path.join(RAW, cls)
        if not os.path.isdir(cdir):
            continue
        seen, good = set(), []
        corrupt = dupes = 0
        for f in sorted(os.listdir(cdir)):
            p = os.path.join(cdir, f)
            try:
                with Image.open(p) as im:
                    im.verify()
                with open(p, "rb") as fh:
                    h = hashlib.md5(fh.read()).hexdigest()
                if h in seen:
                    dupes += 1
                    continue
                seen.add(h)
                good.append(p)
            except Exception:
                corrupt += 1
        random.Random(SEED).shuffle(good)
        n_val = max(1, int(len(good) * 0.2)) if good else 0
        val, train = good[:n_val], good[n_val:]
        for split, items in (("train", train), ("val", val)):
            d = os.path.join(OUT, split, cls)
            os.makedirs(d, exist_ok=True)
            for p in items:
                shutil.copy2(p, os.path.join(d, os.path.basename(p)))
        total_train += len(train); total_val += len(val)
        flag = "  <-- WEAK CLASS" if len(good) < 80 else ""
        lines.append(f"- {cls}: {len(good)} usable (train {len(train)}, val {len(val)}), "
                     f"removed {corrupt} corrupt, {dupes} duplicates{flag}")
        print(lines[-1], flush=True)
    lines += ["", f"TOTAL: {total_train + total_val} images (train {total_train}, val {total_val})"]
    with open(os.path.join(BASE, "dataset_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(lines[-1], flush=True)

if __name__ == "__main__":
    main()
