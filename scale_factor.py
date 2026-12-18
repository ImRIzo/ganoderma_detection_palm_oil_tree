"""Box-size medians, to get the external scale factor from the TRAINING split only.
python scale_factor.py --rf data/train/labels --v2 annotations/instances_train.json
"""
import argparse, json
from pathlib import Path
from statistics import median

ap = argparse.ArgumentParser()
ap.add_argument("--rf", required=True, help="YOLO label folder of the source training data")
ap.add_argument("--v2", required=True, help="external COCO annotation json")
ap.add_argument("--size", type=int, default=640, help="source image size")
a = ap.parse_args()

src = []
for f in Path(a.rf).glob("*.txt"):
    for line in f.read_text().split("\n"):
        v = line.split()
        if v:
            src.append((float(v[3])*a.size, float(v[4])*a.size))
c = json.loads(Path(a.v2).read_text())
pos = {k["id"] for k in c["categories"] if k["name"] == "ganoderma_affected_palm"}
ext = [tuple(n["bbox"][2:4]) for n in c["annotations"] if n["category_id"] in pos]
print(f"boxes: source {len(src)}, external {len(ext)}")
for name, fn in [("width", lambda w, h: w), ("height", lambda w, h: h),
                 ("longer side", max), ("sqrt(area)", lambda w, h: (w*h)**0.5)]:
    s, e = median(fn(*b) for b in src), median(fn(*b) for b in ext)
    print(f"{name:12s} source {s:6.1f}  external {e:6.1f}  factor {s/e:.3f}")
