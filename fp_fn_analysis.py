"""Count TP/FP/FN at a fixed threshold and draw the error cases.
Predictions: one .txt per image: class cx cy w h conf (normalised 0-1).
Ground truth: YOLO labels: class cx cy w h.
"""
import argparse, csv, json
from pathlib import Path
from PIL import Image, ImageDraw

def read(path, w, h, is_pred, cls=None):
    out = []
    if path.exists():
        for line in path.read_text().split("\n"):
            v = line.split()
            if not v or (cls is not None and int(float(v[0])) != cls):
                continue
            cx, cy, bw, bh = (float(x) for x in v[1:5])
            box = ((cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h)
            out.append((box, float(v[5]) if is_pred else 1.0))
    return out

def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw*ih
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/union if union > 0 else 0

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--preds", required=True, help="predictions.csv or a folder of .txt files")
ap.add_argument("--healthy-coco", help="external COCO json, to count FPs on healthy palms")
ap.add_argument("--scale", type=float, default=1.0, help="0.31 for scale-matched tiles")
ap.add_argument("--out", default="errors")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--nms", type=float, default=0.50)
ap.add_argument("--match", type=float, default=0.50)
ap.add_argument("--gt-class", type=int, help="keep only this ground-truth class")
a = ap.parse_args()
if not Path(a.preds).exists():
    raise SystemExit("Predictions not found: " + a.preds)
table = None
if a.preds.endswith(".csv"):
    table = {}
    with open(a.preds) as f:
        for r in csv.DictReader(f):
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            table.setdefault(Path(r["image"]).stem, []).append((box, float(r["confidence"])))
healthy = {}
if a.healthy_coco:
    c = json.loads(Path(a.healthy_coco).read_text())
    ids = {k["id"] for k in c["categories"] if k["name"] == "survey_negative_normal_palm"}
    info = {i["id"]: i for i in c["images"]}
    for n in c["annotations"]:
        if n["category_id"] in ids:
            i = info[n["image_id"]]; W, H = i["width"], i["height"]
            ox = (W - round(W*a.scale))//2; oy = (H - round(H*a.scale))//2
            x, y, bw, bh = (v*a.scale for v in n["bbox"])
            healthy.setdefault(Path(i["file_name"]).stem, []).append((x+ox, y+oy, x+ox+bw, y+oy+bh))
n_healthy_fp = 0
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

rows, panels, T = [], [], [0, 0, 0]
images = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
for p in images:
    im = Image.open(p).convert("RGB"); w, h = im.size
    gt = read(Path(a.labels)/(p.stem+".txt"), w, h, False, a.gt_class)
    raw = table.get(p.stem, []) if table is not None else read(Path(a.preds)/(p.stem+".txt"), w, h, True)
    preds = sorted(raw, key=lambda x: -x[1])
    keep = []
    for box, c in preds:
        if c >= a.conf and all(iou(box, k) <= a.nms for k, _ in keep):
            keep.append((box, c))
    used, tp, fp = set(), [], []
    for box, c in keep:
        best = max((i for i in range(len(gt)) if i not in used),
                   key=lambda i: iou(box, gt[i][0]), default=None)
        if best is not None and iou(box, gt[best][0]) >= a.match:
            used.add(best); tp.append((box, c))
        else:
            fp.append((box, c))
    fn = [g for i, g in enumerate(gt) if i not in used]
    n_healthy_fp += sum(any(iou(b, hb) >= a.match for hb in healthy.get(p.stem, [])) for b, _ in fp)
    T[0] += len(tp); T[1] += len(fp); T[2] += len(fn)
    rows.append([p.name, len(gt), len(tp), len(fp), len(fn)])
    if fp or fn:
        # crop away the grey padding of scaled tiles and enlarge before drawing
        side = round(w*a.scale)
        x0 = y0 = (w - side)//2
        k = 640/side
        im = im.crop((x0, y0, x0+side, y0+side)).resize((640, 640), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for items, colour, tag in ((tp, "lime", "TP"), (fp, "red", "FP"), (fn, "yellow", "FN")):
            for box, c in items:
                b = tuple((v - x0)*k for v in box)
                d.rectangle(b, outline=colour, width=4)
                d.text((b[0]+6, b[1]+6), tag if tag == "FN" else f"{tag} {c:.2f}", fill=colour)
        im.save(out/p.name)
        panels.append((len(fp)+len(fn), im))

with open(out/"per_image.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["image", "gt", "tp", "fp", "fn"]); wr.writerows(rows)

tp, fp, fn = T
P = tp/(tp+fp) if tp+fp else 0
R = tp/(tp+fn) if tp+fn else 0
empty = [r for r in rows if r[1] == 0]
print(f"images={len(rows)} TP={tp} FP={fp} FN={fn} P={P:.3f} R={R:.3f}")
print(f"images without ground truth: {len(empty)}, of which flagged: {sum(r[3] > 0 for r in empty)}")

if a.healthy_coco:
    print(f"false positives on surveyed healthy palms: {n_healthy_fp}")

if panels:
    top = [im for _, im in sorted(panels, key=lambda x: -x[0])[:6]]
    sheet = Image.new("RGB", (1200, 400*((len(top)+2)//3)), "white")
    for i, im in enumerate(top):
        sheet.paste(im.resize((400, 400)), (400*(i % 3), 400*(i//3)))
    sheet.save(out/"error_figure.png", dpi=(300, 300))
