"""Exercise 1: PCB component crop classification (25 classes).

Colab usage:
    from google.colab import drive; drive.mount('/content/drive')
    !python src/classification/train_classification.py \
        --train_root /content/drive/MyDrive/<graph_train_dir> \
        --test_root  /content/drive/MyDrive/<graph_test_dir> \
        --out_dir results/classification

Each image needs a sibling PASCAL-VOC .xml (same stem). Test data is only touched
after model selection and threshold selection are frozen on a validation split
carved out of the official train set (split by physical PCB, never by crop: Graph-F
boards pcb_9f_cc_6 / pcb_9f_cc_9 / ... are crops of one board and stay together).

Fine-tuning (e.g. Graph-W models -> Graph-F):
    !python src/classification/train_classification.py \
        --train_root <graph_f>/train --test_root <graph_f>/test \
        --init_dir <folder with the Graph-W resnet18_sqrtbal.ckpt, ...> --tag graphf --lr_scale 0.3 \
        --out_dir results/classification_graphf --ckpt_dir checkpoints_graphf
Existing checkpoints / stats are never overwritten: the run stops if a target file exists.
"""
import argparse, copy, json, os, random, re, time
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

CLASSES = [  # (id, code, color) -- order defines label index (id - 1)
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

# Source "type word" -> class code, used when the designator is missing/unknown.
TYPE2CODE = {"resistor": "R", "capacitor": "C", "resistor network": "RN", "connector": "J",
             "inductor": "L", "diode": "D", "transistor": "Q", "ic": "U", "led": "LED",
             "switch": "SW", "fuse": "F", "transformer": "T", "button": "BTN",
             "jumper": "JP", "plug": "P", "motor": "M", "thyristor": "CR", "test point": "TP"}
# Source labels that are not components -> void (excluded from train and test).
IGNORE_TYPES = {"text", "component text", "pads", "pins"}
UNMAPPED = {}  # source label -> count, reported at the end so the mapping can be audited


def parse_name(name):
    name = name.strip()
    if name.startswith('"'):
        end = name.index('"', 1)
        return name[1:end].lower(), name[end + 1:].strip()
    typ, _, des = name.partition(" ")
    return typ.lower(), des.strip()


def map_label(name):
    typ, des = parse_name(name)
    if typ in IGNORE_TYPES:
        return None
    m = re.match(r"[A-Za-z]+", des)
    if m:
        prefix = m.group(0).upper()
        for code in CODES_LONGEST_FIRST:  # designator prefix wins, e.g. TP1 -> TP
            if prefix == code:
                return CODE2IDX[code]
    if typ in TYPE2CODE:
        return CODE2IDX[TYPE2CODE[typ]]
    UNMAPPED[name] = UNMAPPED.get(name, 0) + 1
    return None


def load_split(root):
    """Return [(image_path, [(class_idx, (x1, y1, x2, y2)), ...]), ...]."""
    out = []
    for xml in sorted(Path(root).rglob("*.xml")):
        img = next((xml.with_suffix(e) for e in (".jpg", ".jpeg", ".png", ".JPG", ".PNG")
                    if xml.with_suffix(e).exists()), None)
        if img is None:
            continue
        objs = []
        for o in ET.parse(xml).findall("object"):
            c = map_label(o.findtext("name", ""))
            b = o.find("bndbox")
            if c is None or b is None:
                continue
            box = tuple(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
            if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
                objs.append((c, box))
        out.append((img, objs))
    return out


def crop_square(im, box, size, pad=0.10):
    """Context-padded crop, aspect-preserving (pad to square) then resize."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, x1 - pad * w), min(im.width, x2 + pad * w)
    y1, y2 = max(0, y1 - pad * h), min(im.height, y2 + pad * h)
    c = im.crop((int(x1), int(y1), int(x2), int(y2)))
    s = max(c.size)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    canvas.paste(c, ((s - c.width) // 2, (s - c.height) // 2))
    return np.asarray(canvas.resize((size, size), Image.BILINEAR))


def build_crops(items, size):
    X, y = [], []
    for img, objs in items:
        im = Image.open(img).convert("RGB")
        for c, box in objs:
            X.append(crop_square(im, box, size)); y.append(c)
    return np.stack(X), np.array(y)


class Crops(Dataset):
    def __init__(self, X, y, train, aug="base"):
        self.X, self.y = X, y
        if aug == "strong":  # scale/aspect jitter + stronger colour: less reliance on one board's look
            ops = [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                   v2.RandomResizedCrop(X.shape[1], scale=(0.5, 1.0), ratio=(0.75, 1.33), antialias=True),
                   v2.ColorJitter(0.4, 0.4, 0.3, 0.05)]
        else:
            ops = [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.ColorJitter(0.3, 0.3, 0.2, 0.02)]
        self.tf = v2.Compose(ops) if train else None
        self.train = train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).permute(2, 0, 1)
        if self.train:
            x = torch.rot90(x, random.randint(0, 3), (1, 2))  # boards have arbitrary orientation
            x = self.tf(x)
        x = (x.float() / 255 - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) \
            / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return x, int(self.y[i])


def make_model(arch, pretrained=True):
    n = len(CLASSES)
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n)
    elif arch == "mobilenet_v3_small":
        m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    elif arch == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    else:
        raise ValueError(arch)
    return m


def macro_prf(y, pred, conf, t):
    """Macro P/R/F1 over classes present in y. Predictions with conf < t are rejected
    (count as a miss for recall, and are not counted as a prediction for precision)."""
    p = np.where(conf >= t, pred, -1)
    P, R, F = [], [], []
    for c in np.unique(y):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        P.append(pr); R.append(rc); F.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(P)), float(np.mean(R)), float(np.mean(F)), P, R, F


def score(P, R, F1):  # S_cls from the assignment
    return 0.20 * P + 0.20 * R + 0.60 * F1


@torch.no_grad()
def predict(model, X, y, dev, bs=256):
    model.eval()
    probs, loss = [], 0.0
    for xb, yb in DataLoader(Crops(X, y, False), batch_size=bs):
        out = model(xb.to(dev))
        loss += F.cross_entropy(out, yb.to(dev), reduction="sum").item()
        probs.append(F.softmax(out, 1).cpu())
    return torch.cat(probs).numpy(), loss / len(y)


def safe_save(obj, path):
    """Write then fsync, so a checkpoint on a Drive mount is flushed before the runtime can die."""
    path = Path(path); tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    print(f"  saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


def train_trial(cfg, data, dev, out_dir):
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    Xtr, ytr, Xva, yva = data["Xtr"], data["ytr"], data["Xva"], data["yva"]
    model = make_model(cfg["arch"])
    if cfg.get("init_ckpt"):  # fine-tune from an earlier run instead of ImageNet weights
        init = torch.load(cfg["init_ckpt"], map_location="cpu")
        assert init["arch"] == cfg["arch"], f"{cfg['init_ckpt']} is {init['arch']}, expected {cfg['arch']}"
        model.load_state_dict(init["state_dict"])
        print(f"{cfg['name']}: initialised from {cfg['init_ckpt']}")
    model = model.to(dev)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    w = np.where(counts > 0, 1.0 / np.maximum(counts, 1) ** cfg["sampler_power"], 0)
    sampler = WeightedRandomSampler(w[ytr], num_samples=len(ytr), replacement=True)
    loader = DataLoader(Crops(Xtr, ytr, True, cfg.get("aug", "base")), batch_size=cfg["bs"], sampler=sampler,
                        num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * len(loader))
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    ckpt = out_dir / f"{cfg['name']}.ckpt"
    best, best_state, hist, t0, bad_epochs = -1, None, [], time.time(), 0
    for ep in range(cfg["epochs"]):
        model.train(); tl = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = F.cross_entropy(model(xb), yb, label_smoothing=cfg["smoothing"])
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        probs, vl = predict(model, Xva, yva, dev)
        _, _, f1, *_ = macro_prf(yva, probs.argmax(1), probs.max(1), 0.0)
        hist.append({"epoch": ep, "train_loss": tl / len(loader), "val_loss": vl, "val_f1": f1,
                     "val_acc": float((probs.argmax(1) == yva).mean())})
        print(cfg["name"], hist[-1])
        if f1 > best:  # best-so-far is written to disk immediately (survives a Colab disconnect)
            best, best_state, bad_epochs = f1, copy.deepcopy(model.state_dict()), 0
            safe_save({"state_dict": best_state, "arch": cfg["arch"], "classes": CLASSES,
                       "img_size": cfg["img_size"], "epoch": ep, "val_f1": f1}, ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"{cfg['name']}: early stop at epoch {ep} (no val F1 gain for {bad_epochs} epochs)")
                break
    model.load_state_dict(best_state)

    # Threshold chosen on VALIDATION only, then frozen.
    probs, _ = predict(model, Xva, yva, dev)
    grid = np.linspace(0, 1, 101)
    vs = [score(*macro_prf(yva, probs.argmax(1), probs.max(1), t)[:3]) for t in grid]
    t_star = float(grid[int(np.argmax(vs))])
    return model, dict(total=total, trainable=trainable, hist=hist, t_star=t_star, ckpt=ckpt.name,
                       runtime=time.time() - t0, val_best_f1=best)


def evaluate(model, X, y, dev, t):
    probs, loss = predict(model, X, y, dev)
    pred, conf = probs.argmax(1), probs.max(1)
    P, R, F1, pc, rc, fc = macro_prf(y, pred, conf, t)
    present = np.unique(y)
    return {"loss": loss, "precision_macro": P, "recall_macro": R, "f1_macro": F1,
            "S_cls": score(P, R, F1), "accuracy": float((pred == y).mean()),
            "per_class": {CLASSES[c][1]: {"precision": pc[i], "recall": rc[i], "f1": fc[i],
                                          "support": int((y == c).sum())} for i, c in enumerate(present)}}, probs


def plots(name, hist, y, probs, out_dir):
    pred, conf = probs.argmax(1), probs.max(1)
    grid = np.linspace(0, 1, 101)
    curves = np.array([macro_prf(y, pred, conf, t)[:3] for t in grid])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, l in enumerate(["P(t)", "R(t)", "F1(t)"]):
        ax[0].plot(grid, curves[:, i], label=l)
    ax[0].set_xlabel("threshold t"); ax[0].legend(); ax[0].set_title("Test macro P/R/F1 vs t")
    ax[1].plot([h["train_loss"] for h in hist], label="train"); ax[1].plot([h["val_loss"] for h in hist], label="val")
    ax[1].plot([h["val_acc"] for h in hist], label="val acc"); ax[1].legend(); ax[1].set_title("loss / acc")
    cm = np.zeros((len(CLASSES),) * 2, int)
    for a, b in zip(y, pred): cm[a, b] += 1
    ax[2].imshow(cm, cmap="Blues"); ax[2].set_title("Confusion (test)")
    ax[2].set_xticks(range(len(CLASSES))); ax[2].set_xticklabels([c[1] for c in CLASSES], rotation=90, fontsize=6)
    ax[2].set_yticks(range(len(CLASSES))); ax[2].set_yticklabels([c[1] for c in CLASSES], fontsize=6)
    plt.tight_layout(); plt.savefig(out_dir / f"{name}_plots.png", dpi=150); plt.close()


@torch.no_grad()
def draw_boards(model, items, size, dev, t, out_dir, limit=6):
    model.eval(); mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    for img, objs in items[:limit]:
        im = Image.open(img).convert("RGB"); d = ImageDraw.Draw(im)
        for _, box in objs:
            x = (torch.from_numpy(crop_square(im, box, size)).permute(2, 0, 1).float() / 255 - mean) / std
            p = F.softmax(model(x[None].to(dev)), 1)[0]
            if p.max() >= t:
                d.rectangle(box, outline=CLASSES[int(p.argmax())][2], width=3)
        im.save(out_dir / f"{img.stem}_pred.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_root", nargs="+", required=True, help="one or more roots, e.g. Graph-W and Graph-F train")
    ap.add_argument("--test_root", nargs="+", required=True, help="one or more roots; scored per root and combined")
    ap.add_argument("--out_dir", default="results/classification"); ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--img_size", type=int, default=96); ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--aug", choices=["base", "strong"], default="base", help="training augmentation")
    ap.add_argument("--only", nargs="+", help="run just these trials, e.g. resnet18_sqrtbal (default: all three)")
    ap.add_argument("--val_frac", type=float, default=0.15); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_dir", help="fine-tune: folder holding <config_name>.ckpt from an earlier run")
    ap.add_argument("--tag", default="", help="suffix for config/checkpoint names, e.g. graphf")
    ap.add_argument("--lr_scale", type=float, default=1.0, help="multiply every trial's lr (e.g. 0.3 when fine-tuning)")
    a = ap.parse_args()
    out, ck = Path(a.out_dir), Path(a.ckpt_dir); out.mkdir(parents=True, exist_ok=True); ck.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    train_items = [it for r in a.train_root for it in load_split(r)]
    test_sets = {Path(r).parent.name + "/" + Path(r).name: load_split(r) for r in a.test_root}
    test_items = [it for v in test_sets.values() for it in v]
    assert not {p for p, _ in train_items} & {p for p, _ in test_items}, "train/test overlap"
    group = lambda p: re.sub(r"_cc_\d+$", "", p.stem.lower())  # one physical PCB (no-op for Graph-W names)
    groups = sorted({group(p) for p, _ in train_items}); rng = random.Random(a.seed); rng.shuffle(groups)
    val_groups = set(groups[:max(1, int(len(groups) * a.val_frac))])
    val_items = [it for it in train_items if group(it[0]) in val_groups]
    tr_items = [it for it in train_items if group(it[0]) not in val_groups]
    Xtr, ytr = build_crops(tr_items, a.img_size); Xva, yva = build_crops(val_items, a.img_size)
    Xte, yte = build_crops(test_items, a.img_size)
    set_of = np.concatenate([[k] * len(build_crops(v, a.img_size)[1]) for k, v in test_sets.items()])
    print(f"images train/val/test = {len(tr_items)}/{len(val_items)}/{len(test_items)}; "
          f"crops = {len(ytr)}/{len(yva)}/{len(yte)}\nunmapped source labels (ignored): {UNMAPPED}")
    print("train class counts:", {CLASSES[i][1]: int(n) for i, n in enumerate(np.bincount(ytr, minlength=25)) if n})
    json.dump({"classes": [{"id": i + 1, "name": n, "code": c, "color": col} for i, (n, c, col) in enumerate(CLASSES)],
               "type_to_code": TYPE2CODE, "ignored_types": sorted(IGNORE_TYPES), "unmapped_ignored": UNMAPPED,
               "rule": "designator prefix (longest match) first, else source type word"},
              open("data_mapping.json", "w"), indent=2)

    base = dict(seed=a.seed, epochs=a.epochs, img_size=a.img_size, bs=64, smoothing=0.1, patience=a.patience, aug=a.aug)
    cfgs = [dict(base, name="resnet18_sqrtbal", arch="resnet18", lr=1e-3, sampler_power=0.5),
            dict(base, name="mnv3small_sqrtbal", arch="mobilenet_v3_small", lr=2e-3, sampler_power=0.5),
            dict(base, name="effb0_fullbal", arch="efficientnet_b0", lr=1e-3, sampler_power=1.0)]
    if a.only:
        cfgs = [c for c in cfgs if c["name"] in a.only]
        assert cfgs, f"--only matched nothing: {a.only}"
    for cfg in cfgs:
        cfg["lr"] *= a.lr_scale
        if a.init_dir:
            cfg["init_ckpt"] = str(Path(a.init_dir) / f"{cfg['name']}.ckpt")
            assert Path(cfg["init_ckpt"]).exists(), f"missing {cfg['init_ckpt']} (needed to fine-tune {cfg['name']})"
        if a.tag:
            cfg["name"] = f"{cfg['name']}_{a.tag}"
    targets = [ck / f"{c['name']}.ckpt" for c in cfgs] + [ck / "best_classification.ckpt", out / "classification_stats.json"]
    existing = [str(p) for p in targets if p.exists()]
    assert not existing, f"refusing to overwrite earlier results: {existing} - use another --ckpt_dir/--out_dir or --tag"
    data = dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    stats, models = [], {}
    for cfg in cfgs:
        model, r = train_trial(cfg, data, dev, ck)
        val_m, _ = evaluate(model, Xva, yva, dev, r["t_star"])
        test_m, probs = evaluate(model, Xte, yte, dev, r["t_star"])  # test touched only after t* is frozen
        plots(cfg["name"], r["hist"], yte, probs, out)
        stats.append({"config_name": cfg["name"], "seed": cfg["seed"], "epochs": cfg["epochs"], "epochs_run": len(r["hist"]), "total_params": r["total"],
                      "trainable_params": r["trainable"], "train_loss": r["hist"][-1]["train_loss"],
                      "val_loss": r["hist"][-1]["val_loss"], "val_metrics": val_m, "test_metrics": test_m,
                      "test_metrics_by_set": {k: evaluate(model, Xte[set_of == k], yte[set_of == k], dev, r["t_star"])[0] for k in test_sets},
                      "threshold": r["t_star"], "data_ratio": 1.0, "runtime": r["runtime"],
                      "checkpoint_name": r["ckpt"], "config": {k: v for k, v in cfg.items() if k != "name"},
                      "pretrained": f"torchvision {cfg['arch']} IMAGENET1K_V1"})
        models[cfg["name"]] = (model, r["t_star"])
        print(cfg["name"], "val S_cls", val_m["S_cls"], "| test S_cls (combined)", test_m["S_cls"],
              {k: round(v["S_cls"], 4) for k, v in stats[-1]["test_metrics_by_set"].items()})
        json.dump(stats, open(out / "classification_stats.json", "w"), indent=2)  # saved after every trial

    best = max(stats, key=lambda s: s["val_metrics"]["S_cls"])  # selected on VAL, not test
    print("best config (by val):", best["config_name"])
    bc = torch.load(ck / best["checkpoint_name"])
    bc.update(threshold=best["threshold"], config_name=best["config_name"])  # self-contained for inference
    safe_save(bc, ck / "best_classification.ckpt")
    m, t = models[best["config_name"]]
    for v in test_sets.values():
        draw_boards(m, v, a.img_size, dev, t, out)


if __name__ == "__main__":
    main()
