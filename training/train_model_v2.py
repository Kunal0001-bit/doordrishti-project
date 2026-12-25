#!/usr/bin/env python3
"""Fine-tune YOLOv8n-cls on the Doordristi dataset (CPU). Run with venv python.
Outputs: weights/best.pt, weights/confusion_matrix.png, weights/metrics.md"""
import os, shutil, sys
from collections import defaultdict
from ultralytics import YOLO

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "dataset")
RUNS = os.path.join(BASE, "runs")
WEIGHTS = os.path.join(BASE, "weights_v2")

def main():
    os.makedirs(WEIGHTS, exist_ok=True)
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=DATA, epochs=30, imgsz=224, batch=32, workers=2,
        patience=8, seed=42, device="cpu",
        project=RUNS, name="doordristi_v2", plots=True, verbose=True,
    )
    run_dir = os.path.join(RUNS, "doordristi_v2")
    best = os.path.join(run_dir, "weights", "best.pt")
    shutil.copy2(best, os.path.join(WEIGHTS, "best.pt"))

    trained = YOLO(best)
    metrics = trained.val(data=DATA, split="val", imgsz=224, batch=32,
                          workers=2, device="cpu", plots=True,
                          project=RUNS, name="doordristi_val")
    top1 = float(metrics.top1); top5 = float(metrics.top5)

    # Per-class accuracy on the val split
    val_dir = os.path.join(DATA, "val")
    classes = sorted(os.listdir(val_dir))
    correct = defaultdict(int); total = defaultdict(int)
    for cls in classes:
        cdir = os.path.join(val_dir, cls)
        imgs = [os.path.join(cdir, f) for f in sorted(os.listdir(cdir))]
        if not imgs:
            continue
        results = trained.predict(imgs, imgsz=224, device="cpu", verbose=False)
        names = trained.names
        for r in results:
            pred = names[int(r.probs.top1)]
            total[cls] += 1
            if pred == cls:
                correct[cls] += 1

    lines = ["# Doordristi model v2 metrics (14 classes incl. human)", "",
             f"Validation top-1 accuracy: {top1*100:.1f}%",
             f"Validation top-5 accuracy: {top5*100:.1f}%", "",
             "Per-class accuracy (val split):"]
    for cls in classes:
        t = total[cls]
        acc = (correct[cls] / t * 100) if t else 0.0
        lines.append(f"- {cls}: {acc:.1f}% ({correct[cls]}/{t})")
    with open(os.path.join(WEIGHTS, "metrics.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    cm = os.path.join(RUNS, "doordristi_val", "confusion_matrix.png")
    if os.path.exists(cm):
        shutil.copy2(cm, os.path.join(WEIGHTS, "confusion_matrix.png"))
    print("\n".join(lines), flush=True)
    print("TRAINING COMPLETE", flush=True)

if __name__ == "__main__":
    main()
