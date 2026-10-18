"""Exercise 1 standalone inference + evaluation: PCB component classification (25 classes).

Everything project specific (label mapping, crop pre-processing, model construction, forward pass, metrics
and visualisation) lives in this file; only external packages are imported.

Input: boards with PASCAL-VOC .xml boxes (Graph-W style, or Graph-F boxes derived from the masks), one .xml per
image with the same stem. Each box is classified into the 25 classes and drawn in the class colour. Ground-truth
labels (from the .xml) are used only to compute the metrics.

    python src/classification/inference_classification.py \
        --ckpt checkpoints/best_classification.ckpt --test_root <dir_with_xml_and_images> [<dir2> ...] \
        --out_dir results/classification

Threshold t*: taken from --threshold, else from the checkpoint (stored there by training), else 0.0
(no rejection). Predictions with confidence < t* are rejected: a miss for recall, not a prediction for precision.
"""
import argparse, json, re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw

CLASSES = [  # (name, code, assignment colour); index = class id - 1
    ("Resistor", "R", "#E53935"), ("Capacitor", "C", "#1E88E5"),
    ("Integrated Circuit", "U", "#00ACC1"), ("Discrete Transistor", "Q", "#8E24AA"),
    ("Connector", "J", "#FB8C00"), ("Inductor", "L", "#43A047"),
    ("Resistor Coil", "RA", "#6D4C41"), ("Diode", "D", "#D81B60"),
    ("Resistor Network", "RN", "#3949AB"), ("Test Point", "TP", "#C0CA33"),
    ("Integrated Circuit (IC)", "IC", "#00897B"), ("Plug", "P", "#FFB300"),
    ("Thyristor", "CR", "#5E35B1"), ("Motor", "M", "#039BE5"),
    ("Button", "BTN", "#757575"), ("Ferrite Bead", "FB", "#FDD835"),
    ("CRA", "CRA", "#212121"), ("Switch (SW)", "SW", "#7E57C2"),
    ("Transformer", "T", "#F4511E"), ("Fuse", "F", "#2E7D32"),
    ("Vacuum Tube", "V", "#283593"), ("Light Emitting Diode", "LED", "#7CB342"),
    ("Switch (S)", "S", "#546E7A"), ("QA", "QA", "#C2185B"),
    ("Jumper Link", "JP", "#F9A825"),
]
CODE2IDX = {c: i for i, (_, c, _) in enumerate(CLASSES)}
CODES_LONGEST_FIRST = sorted(CODE2IDX, key=len, reverse=True)
TYPE2CODE = {"resistor": "R", "capacitor": "C", "resistor network": "RN", "connector": "J",
             "inductor": "L", "diode": "D", "transistor": "Q", "ic": "U", "led": "LED",
             "switch": "SW", "fuse": "F", "transformer": "T", "button": "BTN",
             "jumper": "JP", "plug": "P", "motor": "M", "thyristor": "CR", "test point": "TP"}
IGNORE_TYPES = {"text", "component text", "pads", "pins"}  # void: not components
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def parse_name(name):
    name = name.strip()
    if name.startswith('"'):
        end = name.index('"', 1)
        return name[1:end].lower(), name[end + 1:].strip()
    typ, _, des = name.partition(" ")
    return typ.lower(), des.strip()


def map_label(name):
    """Source label '<type> <designator>' -> class index, or None (void / unmapped, ignored)."""
    typ, des = parse_name(name)
    if typ in IGNORE_TYPES:
        return None
    m = re.match(r"[A-Za-z]+", des)
    if m and m.group(0).upper() in CODE2IDX:  # designator prefix wins, e.g. TP1 -> TP
        prefix = m.group(0).upper()
        return CODE2IDX[next(c for c in CODES_LONGEST_FIRST if c == prefix)]
    return CODE2IDX[TYPE2CODE[typ]] if typ in TYPE2CODE else None


def load_split(root):
    """[(image_path, [(class_idx, (x1, y1, x2, y2)), ...]), ...] from every .xml under root."""
    out = []
    for xml in sorted(Path(root).rglob("*.xml")):
        img = next((xml.with_suffix(e) for e in (".jpg", ".jpeg", ".png", ".JPG", ".PNG")
                    if xml.with_suffix(e).exists()), None)
        if img is None:
            continue
        objs = []
        for o in ET.parse(xml).findall("object"):
            c, b = map_label(o.findtext("name", "")), o.find("bndbox")
            if c is None or b is None:
                continue
            box = tuple(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
            if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
                objs.append((c, box))
        out.append((img, objs))
    return out


def crop_square(im, box, size, pad=0.10):
    """Context-padded crop (10% of the box), aspect preserving: padded to a square, then resized."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, x1 - pad * w), min(im.width, x2 + pad * w)
    y1, y2 = max(0, y1 - pad * h), min(im.height, y2 + pad * h)
    c = im.crop((int(x1), int(y1), int(x2), int(y2)))
    s = max(c.size)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return np.asarray(canvas.resize((size, size), Image.BILINEAR))


def make_model(arch):
    n = len(CLASSES)
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(m.fc.in_features, n)
    elif arch == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights=None); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    elif arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=None); m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    else:
        raise ValueError(f"unknown arch {arch}")
    return m


def to_tensor(crop):
    x = torch.from_numpy(crop.copy()).permute(2, 0, 1).float() / 255
    return (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


@torch.no_grad()
def predict_board(model, im, objs, size, dev, bs=256):
    """Softmax probabilities for every box of one board, shape (n_boxes, 25)."""
    xs = [to_tensor(crop_square(im, box, size)) for _, box in objs]
    out = [F.softmax(model(torch.stack(xs[i:i + bs]).to(dev)), 1).cpu() for i in range(0, len(xs), bs)]
    return torch.cat(out).numpy() if out else np.zeros((0, len(CLASSES)), np.float32)


def macro_prf(y, pred, conf, t):
    """Macro P/R/F1 over the classes present in y; conf < t counts as a miss (recall) and as no prediction (precision)."""
    p = np.where(conf >= t, pred, -1)
    P, R, F1 = [], [], []
    for c in np.unique(y):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        P.append(pr); R.append(rc); F1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(P)), float(np.mean(R)), float(np.mean(F1)), P, R, F1


def s_cls(P, R, F1):
    return 0.20 * P + 0.20 * R + 0.60 * F1


def metrics(y, probs, t):
    pred, conf = probs.argmax(1), probs.max(1)
    P, R, F1, pc, rc, fc = macro_prf(y, pred, conf, t)
    present = np.unique(y)
    return {"precision_macro": P, "recall_macro": R, "f1_macro": F1, "S_cls": s_cls(P, R, F1),
            "accuracy": float((pred == y).mean()), "n_boxes": int(len(y)), "threshold": t,
            "per_class": {CLASSES[c][1]: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]),
                                          "support": int((y == c).sum())} for i, c in enumerate(present)}}


def save_plots(y, probs, out_dir, t, tag=""):
    pred, conf = probs.argmax(1), probs.max(1)
    grid = np.linspace(0, 1, 101)
    curves = np.array([macro_prf(y, pred, conf, g)[:3] for g in grid])
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, name in enumerate(["P(t)", "R(t)", "F1(t)"]):
        ax.plot(grid, curves[:, i], label=name)
    ax.axvline(t, color="k", ls="--", lw=1, label=f"t*={t:.2f}"); ax.set_xlabel("threshold t"); ax.legend()
    ax.set_title("Macro precision / recall / F1 vs threshold"); plt.tight_layout()
    plt.savefig(out_dir / f"{tag}inference_prf_vs_threshold.png", dpi=150); plt.close()
    cm = np.zeros((len(CLASSES),) * 2, int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    fig, ax = plt.subplots(figsize=(8, 7)); ax.imshow(cm, cmap="Blues")
    codes = [c[1] for c in CLASSES]
    ax.set_xticks(range(25)); ax.set_xticklabels(codes, rotation=90, fontsize=7)
    ax.set_yticks(range(25)); ax.set_yticklabels(codes, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix"); plt.tight_layout()
    plt.savefig(out_dir / f"{tag}inference_confusion_matrix.png", dpi=150); plt.close()


def draw_board(im, objs, probs, t, path):
    """Boxes coloured by the predicted class (assignment palette); rejected boxes (conf < t) are left undrawn."""
    d = ImageDraw.Draw(im)
    width = max(2, im.width // 600)
    for (_, box), p in zip(objs, probs):
        if p.max() >= t:
            d.rectangle(box, outline=CLASSES[int(p.argmax())][2], width=width)
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/best_classification.ckpt")
    ap.add_argument("--test_root", nargs="+", required=True, help="folders with images + .xml boxes (one or more)")
    ap.add_argument("--out_dir", default="results/classification")
    ap.add_argument("--threshold", type=float, default=None, help="override t* (default: stored in the checkpoint)")
    ap.add_argument("--tag", default="", help="prefix for every output file name (e.g. the trial name), so several models can share one folder")
    ap.add_argument("--limit", type=int, default=6, help="overlays per test folder (0 = all boards)")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.tag}_" if a.tag else ""
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(a.ckpt, map_location="cpu")
    model = make_model(ck["arch"]); model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    size = int(ck.get("img_size", 96))
    t = a.threshold if a.threshold is not None else float(ck.get("threshold", 0.0))
    print(f"checkpoint {a.ckpt}: arch={ck['arch']} img_size={size} threshold={t:.2f} "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    ys, ps, per_set = [], [], {}
    for root in a.test_root:
        items = load_split(root)
        sy, sp = [], []
        for k, (img, objs) in enumerate(items):
            im = Image.open(img).convert("RGB")
            probs = predict_board(model, im, objs, size, dev)
            sy += [c for c, _ in objs]; sp.append(probs)
            if a.limit == 0 or k < a.limit:
                draw_board(im, objs, probs, t, out / f"{tag}{Path(root).parent.name}_{Path(root).name}_{img.stem}_pred.png")
        sy = np.array(sy); sp = np.concatenate(sp) if sp else np.zeros((0, 25))
        per_set[f"{Path(root).parent.name}/{Path(root).name}"] = metrics(sy, sp, t)
        ys.append(sy); ps.append(sp)
        m = per_set[f"{Path(root).parent.name}/{Path(root).name}"]
        print(f"{root}: boards={len(items)} boxes={len(sy)} P={m['precision_macro']:.3f} R={m['recall_macro']:.3f} "
              f"F1={m['f1_macro']:.3f} S_cls={m['S_cls']:.3f}")
    y, probs = np.concatenate(ys), np.concatenate(ps)
    combined = metrics(y, probs, t)
    print(f"COMBINED: boxes={len(y)} P={combined['precision_macro']:.3f} R={combined['recall_macro']:.3f} "
          f"F1={combined['f1_macro']:.3f} S_cls={combined['S_cls']:.3f}")
    save_plots(y, probs, out, t, tag)
    json.dump({"checkpoint": a.ckpt, "arch": ck["arch"], "img_size": size, "threshold": t,
               "total_params": sum(p.numel() for p in model.parameters()),
               "combined": combined, "by_set": per_set},
              open(out / f"{tag}inference_metrics.json", "w"), indent=2)
    print("wrote", out / f"{tag}inference_metrics.json")


if __name__ == "__main__":
    main()
