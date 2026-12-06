import pandas as pd
from PIL import Image, ImageDraw

CLASS_NAMES = ["longitudinal crack", "transverse crack", "alligator crack",
               "other corruption", "pothole"]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_counts(preds, refs, thr=0.5, same_class=True):
    """Greedy IoU matching. Returns (TP, FP, FN) of preds against refs."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda d: -d.get("conf", 1.0)):
        best, best_i = 0.0, None
        for i, g in enumerate(refs):
            if i in used or (same_class and g["label"] != p["label"]):
                continue
            s = iou(p["box"], g["box"])
            if s > best:
                best, best_i = s, i
        if best_i is not None and best >= thr:
            used.add(best_i)
            tp += 1
    return tp, len(preds) - tp, len(refs) - tp


def load_gt(label_path, w, h):
    """Read a YOLO .txt label file into pixel-coordinate boxes."""
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        if line.strip():
            c, xc, yc, bw, bh = map(float, line.split()[:5])
            out.append({"label": CLASS_NAMES[int(c)],
                        "box": [(xc - bw / 2) * w, (yc - bh / 2) * h,
                                (xc + bw / 2) * w, (yc + bh / 2) * h]})
    return out


def draw_boxes(image_path, dets, color="red"):
    img = Image.open(image_path).convert("RGB")
    d = ImageDraw.Draw(img)
    lw = max(3, img.width // 300)
    for det in dets:
        x1, y1, x2, y2 = det["box"]
        d.rectangle((x1, y1, x2, y2), outline=color, width=lw)
        tag = det["label"] + (f' {det["conf"]:.2f}' if "conf" in det else "")
        d.text((x1, max(0, y1 - 12)), tag, fill=color)
    return img


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score_vs_gt(rows):
    """Per-image TP/FP/FN for YOLO and Gemini against ground truth."""
    recs = []
    for r in rows:
        rec = {"image": r["image"], "gt_boxes": len(r["gt"])}
        for who in ("yolo", "gemini"):
            tp, fp, fn = match_counts(r[who], r["gt"])
            rec.update({f"{who}_boxes": len(r[who]), f"{who}_tp": tp,
                        f"{who}_fp": fp, f"{who}_fn": fn,
                        f"{who}_ms": r[f"{who}_ms"]})
        recs.append(rec)
    return pd.DataFrame(recs)


def summary_vs_gt(df):
    out = {}
    for who in ("yolo", "gemini"):
        p, r, f = prf(df[f"{who}_tp"].sum(), df[f"{who}_fp"].sum(), df[f"{who}_fn"].sum())
        out[who] = {"precision": p, "recall": r, "f1": f, "avg_ms": df[f"{who}_ms"].mean()}
    return pd.DataFrame(out).T.round(3)


def agreement(rows):
    """No ground truth: how much do YOLO and Gemini agree with each other?"""
    recs = []
    for r in rows:
        tp_same, gem_only, yolo_only = match_counts(r["gemini"], r["yolo"])
        tp_any, _, _ = match_counts(r["gemini"], r["yolo"], same_class=False)
        yd, gd = len(r["yolo"]) > 0, len(r["gemini"]) > 0
        status = ("Both detect damage" if yd and gd else
                  "Both find nothing" if not yd and not gd else
                  "Only YOLO detects" if yd else "Only Gemini detects")
        recs.append({"image": r["image"], "yolo_boxes": len(r["yolo"]),
                     "gemini_boxes": len(r["gemini"]),
                     "agree_same_class": tp_same, "agree_any_class": tp_any,
                     "yolo_only": yolo_only, "gemini_only": gem_only,
                     "status": status,
                     "yolo_ms": r["yolo_ms"], "gemini_ms": r["gemini_ms"]})
    return pd.DataFrame(recs)