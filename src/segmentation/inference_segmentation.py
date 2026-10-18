"""CS F425 Exercise 2 - standalone instance-segmentation inference, metrics and visualisation.

Everything project-specific lives in this file (model construction incl. the HighResProto384 head, pre-processing,
tiled / whole-board forward pass, post-processing, tile merging, board-level metrics, plots and overlays); only external
packages are imported (torch, torchvision, ultralytics, numpy, opencv, matplotlib).

Usage:
    python inference_segmentation.py --ckpt checkpoints/best_segment.ckpt --data <dir> --out results/segmentation
<dir> holds board images, either directly or in <dir>/images/. If <dir>/masks/ holds the RGB class masks
(<board>_mask.png, FPIC palette), metrics are computed: AP50, mAP@[0.50:0.95], mask F1 at the frozen threshold t*,
class-wise AP/F1, P(t)/R(t)/F1(t) and PR curves. Predicted instance masks are drawn translucently in the assignment
palette. --input_scale is the scale of the supplied images relative to the original full-resolution boards
(1.0 for raw Graph-F boards, 0.5 for the prepared boards/ split written by src/segmentation/prepare_data.py).
"""
import argparse, json, math, re, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils.nms import non_max_suppression

# (code, display name, FPIC source mask RGB, assignment colour) - canonical ID = index + 1
CLASSES = [
    ("R", "Resistor (R)", (255, 0, 0), "#E53935"), ("C", "Capacitor (C)", (255, 255, 0), "#1E88E5"),
    ("U", "Integrated Circuit (U)", (0, 234, 255), "#00ACC1"), ("Q", "Discrete Transistor (Q)", (170, 0, 255), "#8E24AA"),
    ("J", "Connector (J)", (255, 127, 0), "#FB8C00"), ("L", "Inductor (L)", (191, 255, 0), "#43A047"),
    ("RA", "Resistor Coil (RA)", (0, 149, 255), "#6D4C41"), ("D", "Diode (D)", (106, 255, 0), "#D81B60"),
    ("RN", "Resistor Network (RN)", (0, 64, 255), "#3949AB"), ("TP", "Test Point (TP)", (237, 185, 185), "#C0CA33"),
    ("IC", "Integrated Circuit (IC)", (185, 215, 237), "#00897B"), ("P", "Plug (P)", (231, 233, 185), "#FFB300"),
    ("CR", "Thyristor (CR)", (220, 185, 237), "#5E35B1"), ("M", "Motor (M)", (185, 237, 224), "#039BE5"),
    ("BTN", "Button (BTN)", (143, 35, 35), "#757575"), ("FB", "Ferrite Bead (FB)", (35, 98, 143), "#FDD835"),
    ("CRA", "CRA", (143, 106, 35), "#212121"), ("SW", "Switch (SW)", (107, 35, 143), "#7E57C2"),
    ("T", "Transformer (T)", (79, 143, 35), "#F4511E"), ("F", "Fuse (F)", (115, 115, 115), "#2E7D32"),
    ("V", "Vacuum Tube (V)", (204, 204, 204), "#283593"), ("LED", "Light Emitting Diode (LED)", (245, 130, 48), "#7CB342"),
    ("S", "Switch (S)", (220, 190, 255), "#546E7A"), ("QA", "QA", (170, 255, 195), "#C2185B"),
    ("JP", "Jumper Link (JP)", (255, 250, 200), "#F9A825"),
]
NAMES = [n for _, n, _, _ in CLASSES]
BGR = [(int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)) for *_, h in CLASSES]
IOU_THRS = np.linspace(0.5, 0.95, 10)
T_GRID = np.linspace(0, 1, 101)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

_LUT = np.full(1 << 24, 255, np.uint8)   # packed RGB -> class index, 254 = background, 255 = unknown colour
_LUT[0] = 254
for _i, (_, _, (_r, _g, _b), _) in enumerate(CLASSES):
    _LUT[(_r << 16) | (_g << 8) | _b] = _i


# ----------------------------------------------------------------------------------------------- model construction
class HighResProto384(nn.Module):
    """YOLOv8 proto head (stride 4) -> 2x bilinear + zero-init depthwise-separable residual refinement (stride 2)."""

    def __init__(self, orig_proto, c_proto=32):
        super().__init__()
        self.cv1, self.upsample, self.cv2, self.cv3 = orig_proto.cv1, orig_proto.upsample, orig_proto.cv2, orig_proto.cv3
        self.refine_dw = nn.Conv2d(c_proto, c_proto, 3, padding=1, groups=c_proto, bias=False)
        self.refine_bn = nn.BatchNorm2d(c_proto)
        self.act = nn.SiLU(inplace=True)
        self.refine_pw = nn.Conv2d(c_proto, c_proto, 1, bias=True)

    def forward(self, x):
        p = self.cv3(self.cv2(self.upsample(self.cv1(x))))
        base = F.interpolate(p, scale_factor=2.0, mode="bilinear", align_corners=False)
        return torch.clamp(base + self.refine_pw(self.act(self.refine_bn(self.refine_dw(base)))), -15.0, 15.0)


def load_model(ckpt_path, device):
    """Rebuild the network from a plain checkpoint (architecture yaml + state_dict + inference settings)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck.get("format") == "csf425-seg-v1", f"{ckpt_path} is not an Exercise 2 checkpoint"
    model = SegmentationModel(cfg=ck["arch_yaml"], nc=ck["nc"], verbose=False)
    # Fine-tuning keeps the pretrained head's class-branch width (80 for COCO weights) instead of the nc-derived one
    # (Ultralytics BaseModel.load); rebuild that branch at the trained width before loading the weights.
    head, hi = model.model[-1], len(model.model) - 1
    width = ck["state_dict"][f"model.{hi}.cv3.0.0.conv.weight"].shape[0]
    if head.cv3[0][0].conv.out_channels != width:
        donor_yaml = dict(ck["arch_yaml"], nc=width)
        donor = SegmentationModel(cfg=donor_yaml, nc=width, verbose=False).model[-1].cv3
        for s, d in zip(donor, head.cv3):
            s[-1] = nn.Conv2d(s[-1].in_channels, d[-1].out_channels, 1)
        head.cv3 = donor
    if ck["hires_proto"]:
        head = model.model[-1]
        head.proto = HighResProto384(head.proto, c_proto=head.nm)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.to(device).eval(), ck


def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------------------------- forward / decode
def _forward(model, batch, ck, conf, max_det):
    """batch: float tensor (B,3,H,W) in [0,1]. Returns per image (dets[n,6], mask logits at proto res [n,mh,mw])."""
    out = model(batch)
    y, proto = out[0] if isinstance(out[0], (tuple, list)) else (out[0], out[1][-1])
    dets = non_max_suppression(y, conf_thres=conf, iou_thres=ck["nms_iou"], nc=ck["nc"], max_det=max_det)
    res = []
    for i, d in enumerate(dets):
        nm = proto.shape[1]
        logits = (d[:, 6:6 + nm] @ proto[i].float().view(nm, -1)).view(-1, *proto.shape[2:]) if len(d) else proto.new_zeros((0, *proto.shape[2:]))
        res.append((d[:, :6], logits))
    return res


def _to_instances(dets, logits, in_hw, scale, ox, oy, region_hw, interior):
    """Map detections of one network input back to board (work-scale) coordinates with exact-resampled masks.

    scale = input px per board px; (ox, oy) = board offset of the input; region_hw = board area covered by the input;
    interior = (left, top, right, bottom) flags: that edge of the input lies inside the board (tile seam)."""
    insts = []
    if not len(dets):
        return insts
    r = logits.shape[1] / in_hw[0]                                     # proto px per input px
    rh, rw = region_hw
    for (x1, y1, x2, y2, score, cls), lg in zip(dets.tolist(), logits):
        bx1, by1 = max(0, math.floor(x1 / scale)), max(0, math.floor(y1 / scale))
        bx2, by2 = min(rw, math.ceil(x2 / scale)), min(rh, math.ceil(y2 / scale))
        if bx2 <= bx1 or by2 <= by1:
            continue
        box = torch.tensor([[0, bx1 * scale * r, by1 * scale * r, bx2 * scale * r, by2 * scale * r]], dtype=lg.dtype, device=lg.device)
        m = roi_align(lg[None, None], box, output_size=(by2 - by1, bx2 - bx1), spatial_scale=1.0, sampling_ratio=2, aligned=True)[0, 0] > 0
        m = m.cpu().numpy()
        if not m.any():
            continue
        trunc = (interior[0] and bx1 <= 1) or (interior[1] and by1 <= 1) or (interior[2] and bx2 >= rw - 1) or (interior[3] and by2 >= rh - 1)
        insts.append({"cls": int(cls), "score": float(score), "x": ox + bx1, "y": oy + by1, "mask": m, "trunc": bool(trunc)})
    return insts


def _letterbox(img, size_hw):
    """Pad (bottom/right) an RGB uint8 image to size_hw and convert to a CHW float tensor."""
    out = np.full((*size_hw, 3), 114, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img
    return torch.from_numpy(out).permute(2, 0, 1).float() / 255.0


def tile_origins(length, tile, stride):
    if length <= tile:
        return [0]
    xs = list(range(0, length - tile + 1, stride))
    if xs[-1] != length - tile:
        xs.append(length - tile)
    return xs


@torch.no_grad()
def predict_board(model, ck, img_bgr, conf=0.001, max_det=300, batch=8):
    """img_bgr at the checkpoint's work scale. Returns instances with masks in board coordinates."""
    device = next(model.parameters()).device
    rgb = img_bgr[..., ::-1]
    H, W = rgb.shape[:2]
    if ck["mode"] == "whole":
        s = ck["imgsz"] / max(H, W)
        small = cv2.resize(np.ascontiguousarray(rgb), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        hw = tuple(int(math.ceil(v / 32) * 32) for v in small.shape[:2])
        (dets, lg), = _forward(model, _letterbox(small, hw)[None].to(device), ck, conf, max_det)
        return _to_instances(dets, lg, hw, s, 0, 0, (H, W), (False,) * 4)
    T, stride = ck["tile"], ck["tile"] - ck["tile_overlap"]
    jobs = [(x, y) for y in tile_origins(H, T, stride) for x in tile_origins(W, T, stride)]
    insts = []
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        crops = [np.ascontiguousarray(rgb[y:y + T, x:x + T]) for x, y in chunk]
        hw = (T, T)
        res = _forward(model, torch.stack([_letterbox(c, hw) for c in crops]).to(device), ck, conf, max_det)
        for (x, y), c, (dets, lg) in zip(chunk, crops, res):
            interior = (x > 0, y > 0, x + c.shape[1] < W, y + c.shape[0] < H)
            insts += _to_instances(dets, lg, hw, 1.0, x, y, c.shape[:2], interior)
    return merge_tiles(insts)


def _overlap(a, b, local=False):
    """Pixel intersection of two instances (masks in board coordinates). local=True also returns each mask's pixel
    count inside the intersection of their boxes."""
    x1, y1 = max(a["x"], b["x"]), max(a["y"], b["y"])
    x2 = min(a["x"] + a["mask"].shape[1], b["x"] + b["mask"].shape[1])
    y2 = min(a["y"] + a["mask"].shape[0], b["y"] + b["mask"].shape[0])
    if x2 <= x1 or y2 <= y1:
        return (0, 0, 0) if local else 0
    ma = a["mask"][y1 - a["y"]:y2 - a["y"], x1 - a["x"]:x2 - a["x"]]
    mb = b["mask"][y1 - b["y"]:y2 - b["y"], x1 - b["x"]:x2 - b["x"]]
    inter = int(np.count_nonzero(ma & mb))
    return (inter, int(np.count_nonzero(ma)), int(np.count_nonzero(mb))) if local else inter


def _union(a, b):
    x1, y1 = min(a["x"], b["x"]), min(a["y"], b["y"])
    x2 = max(a["x"] + a["mask"].shape[1], b["x"] + b["mask"].shape[1])
    y2 = max(a["y"] + a["mask"].shape[0], b["y"] + b["mask"].shape[0])
    m = np.zeros((y2 - y1, x2 - x1), bool)
    for o in (a, b):
        m[o["y"] - y1:o["y"] - y1 + o["mask"].shape[0], o["x"] - x1:o["x"] - x1 + o["mask"].shape[1]] |= o["mask"]
    return {"cls": a["cls"], "score": max(a["score"], b["score"]), "x": x1, "y": y1, "mask": m, "trunc": a["trunc"] and b["trunc"]}


def merge_tiles(insts, thr=0.5):
    """Merge same-class detections from overlapping tiles.
    * either piece cut by a tile seam: the pieces are one object if their masks agree inside the intersection of their
      boxes (local IoU > thr) and that shared part is >= 20% of the smaller piece (so parts that merely touch across a
      seam stay separate); their masks are united, which restores large parts split across tiles;
    * neither cut: a mask covered by > thr of the smaller one is a duplicate; the lower-scoring one is dropped."""
    kept_all = []
    for c in sorted({i["cls"] for i in insts}):
        kept = []
        for inst in sorted((i for i in insts if i["cls"] == c), key=lambda i: -i["score"]):
            inst["area"] = int(np.count_nonzero(inst["mask"]))
            for j, k in enumerate(kept):
                inter, na, nb = _overlap(inst, k, local=True)
                if not inter:
                    continue
                if inst["trunc"] or k["trunc"]:
                    if inter > thr * (na + nb - inter) and inter > 0.2 * min(inst["area"], k["area"]):
                        kept[j] = _union(k, inst)
                        kept[j]["area"] = int(np.count_nonzero(kept[j]["mask"]))
                        break
                elif inter > thr * min(inst["area"], k["area"]):
                    break
            else:
                kept.append(inst)
        kept_all += kept
    return kept_all


# ------------------------------------------------------------------------------------------------------ ground truth
def gt_instances(mask_bgr, min_area=3):
    """One instance per 8-connected region of each palette colour (the masks carry no instance ids)."""
    m = mask_bgr.astype(np.uint32)
    cmap = _LUT[(m[..., 2] << 16) | (m[..., 1] << 8) | m[..., 0]]
    out = []
    for c in np.unique(cmap):
        if c >= len(CLASSES):
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats((cmap == c).view(np.uint8), connectivity=8)
        for j in range(1, n):
            x, y, w, h, area = stats[j]
            if area >= min_area:
                out.append({"cls": int(c), "x": int(x), "y": int(y), "mask": lab[y:y + h, x:x + w] == j})
    return out


# ----------------------------------------------------------------------------------------------------------- metrics
def match_board(preds, gts):
    """Greedy COCO-style matching per class. Returns {cls: (scores[n], tp[n,10], n_gt)} for this board."""
    out = {}
    for c in {p["cls"] for p in preds} | {g["cls"] for g in gts}:
        P = sorted((p for p in preds if p["cls"] == c), key=lambda p: -p["score"])
        G = [g for g in gts if g["cls"] == c]
        tp = np.zeros((len(P), len(IOU_THRS)), bool)
        if P and G:
            pa = [int(np.count_nonzero(p["mask"])) for p in P]
            ga = [int(np.count_nonzero(g["mask"])) for g in G]
            pb = np.array([[p["x"], p["y"], p["x"] + p["mask"].shape[1], p["y"] + p["mask"].shape[0]] for p in P])
            gb = np.array([[g["x"], g["y"], g["x"] + g["mask"].shape[1], g["y"] + g["mask"].shape[0]] for g in G])
            iou = np.zeros((len(P), len(G)))
            ov = ((pb[:, None, 0] < gb[None, :, 2]) & (gb[None, :, 0] < pb[:, None, 2]) &
                  (pb[:, None, 1] < gb[None, :, 3]) & (gb[None, :, 1] < pb[:, None, 3]))
            for i, j in zip(*np.nonzero(ov)):
                inter = _overlap(P[i], G[j])
                iou[i, j] = inter / (pa[i] + ga[j] - inter) if inter else 0.0
            for t, thr in enumerate(IOU_THRS):
                free = np.ones(len(G), bool)
                for i in range(len(P)):
                    cand = np.where(free & (iou[i] >= thr), iou[i], -1)
                    j = int(cand.argmax())
                    if cand[j] >= 0:
                        tp[i, t], free[j] = True, False
        out[c] = (np.array([p["score"] for p in P]), tp, len(G))
    return out


def accumulate(board_matches):
    acc = {}
    for bm in board_matches:
        for c, (s, tp, ng) in bm.items():
            a = acc.setdefault(c, [[], [], 0])
            a[0].append(s), a[1].append(tp)
            a[2] += ng
    return {c: (np.concatenate(s) if s else np.zeros(0), np.concatenate(tp) if tp else np.zeros((0, 10), bool), ng)
            for c, (s, tp, ng) in acc.items()}


def _ap(tp, n_gt):
    """COCO 101-point interpolated AP for one class and IoU threshold (tp sorted by descending score)."""
    if n_gt == 0:
        return float("nan")
    if not len(tp):
        return 0.0
    tpc = np.cumsum(tp)
    rec, prec = tpc / n_gt, tpc / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def compute_metrics(acc, threshold=None):
    """Macro metrics over classes with ground truth. threshold=None -> t* = argmax macro F1(t) (use on val only)."""
    classes = sorted(c for c, (_, _, ng) in acc.items() if ng > 0)
    per, curves = {}, {"t": T_GRID.tolist(), "P": [], "R": [], "F1": []}
    Pt, Rt, Ft = [], [], []
    for c in classes:
        s, tp, ng = acc[c]
        o = np.argsort(-s, kind="stable")
        s, tp = s[o], tp[o]
        aps = [_ap(tp[:, t], ng) for t in range(len(IOU_THRS))]
        n_above = np.searchsorted(-s, -T_GRID, side="right")            # preds with score >= t
        tpc = np.concatenate([[0], np.cumsum(tp[:, 0])])[n_above]
        p = np.where(n_above > 0, tpc / np.maximum(n_above, 1), 0.0)
        r = tpc / ng
        f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
        Pt.append(p), Rt.append(r), Ft.append(f)
        tpc50 = np.cumsum(tp[:, 0])
        rec = tpc50 / ng if len(s) else np.zeros(0)
        prec = tpc50 / np.arange(1, len(s) + 1) if len(s) else np.zeros(0)
        per[c] = {"class": NAMES[c], "n_gt": int(ng), "n_pred": int(len(s)), "AP50": aps[0], "AP50_95": float(np.mean(aps)),
                  "_s": s, "_tp50": tp[:, 0], "_pr": (rec, prec)}
    if not classes:
        return None
    Pm, Rm, Fm = np.mean(Pt, 0), np.mean(Rt, 0), np.mean(Ft, 0)
    t_star = float(T_GRID[int(np.argmax(Fm))]) if threshold is None else float(threshold)
    f1s = []
    for c in classes:                                                   # exact F1 at t* (not read off the grid)
        d = per[c]
        k = int(np.count_nonzero(d["_s"] >= t_star))
        tpk = int(d["_tp50"][:k].sum())
        p, r = (tpk / k if k else 0.0), tpk / d["n_gt"]
        d.update(P=p, R=r, F1=(2 * p * r / (p + r) if p + r else 0.0))
        f1s.append(d["F1"])
    ap50 = float(np.mean([per[c]["AP50"] for c in classes]))
    map95 = float(np.mean([per[c]["AP50_95"] for c in classes]))
    f1 = float(np.mean(f1s))
    curves.update(P=Pm.tolist(), R=Rm.tolist(), F1=Fm.tolist())
    rgrid = np.linspace(0, 1, 101)
    pr = []
    for c in classes:
        rec, prec = per[c]["_pr"]
        env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
        idx = np.searchsorted(rec, rgrid, side="left")
        pr.append([env[i] if i < len(env) else 0.0 for i in idx])
    curves["PR_recall"], curves["PR_precision"] = rgrid.tolist(), np.mean(pr, 0).tolist()
    for c in classes:
        for k in ("_s", "_tp50", "_pr"):
            per[c].pop(k)
    return {"AP50": ap50, "mAP_50_95": map95, "F1_mask": f1,
            "S_seg": 0.20 * ap50 + 0.50 * map95 + 0.30 * f1, "threshold": t_star,
            "P": float(np.mean([per[c]["P"] for c in classes])), "R": float(np.mean([per[c]["R"] for c in classes])),
            "class_wise_AP50": {per[c]["class"]: round(per[c]["AP50"], 4) for c in classes},
            "class_wise_AP50_95": {per[c]["class"]: round(per[c]["AP50_95"], 4) for c in classes},
            "class_wise_F1": {per[c]["class"]: round(per[c]["F1"], 4) for c in classes},
            "per_class": [per[c] for c in classes], "curves": curves}


# ------------------------------------------------------------------------------------------------------- data access
def list_boards(data_dir):
    d = Path(data_dir)
    idir = d / "images" if (d / "images").is_dir() else d
    key = lambda p: re.sub(r"_(image|img|mask|masks)$", "", p.stem.lower())
    mdir = d / "masks"
    masks = {key(p): p for p in mdir.iterdir() if p.suffix.lower() in IMAGE_EXTS} if mdir.is_dir() else {}
    imgs = sorted(p for p in idir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return [(key(p), p, masks.get(key(p))) for p in imgs]


def load_board(img_path, mask_path, factor):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_COLOR) if mask_path else None
    if abs(factor - 1.0) > 1e-6:
        size = (round(img.shape[1] * factor), round(img.shape[0] * factor))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    if mask is not None and mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, mask


def _run_set(model, ck, data_dir, input_scale, conf, vis_limit, log):
    boards = list_boards(data_dir)
    factor = ck["work_scale"] / input_scale
    matches, vis_queue, t0 = [], [], time.time()
    for i, (key, ip, mp) in enumerate(boards, 1):
        img, mask = load_board(ip, mp, factor)
        preds = predict_board(model, ck, img, conf=conf)
        if mask is not None:
            matches.append(match_board(preds, gt_instances(mask)))
        if len(vis_queue) < vis_limit:
            vis_queue.append((key, img, mask, preds))
        log(f"  [{i}/{len(boards)}] {key}: {len(preds)} instances ({time.time() - t0:.0f}s)")
    return matches, vis_queue, len(boards)


def evaluate_sets(model, ck, sets, threshold=None, conf=0.001, vis_dir=None, vis_limit=0, log=print):
    """sets = [(name, data_dir, input_scale), ...]. Metrics are computed on all sets together (classes macro-averaged
    over the union) and per set. threshold=None picks t* on the combined data (validation only); pass the frozen t*
    for test data. Returns (combined_metrics, {name: metrics}, n_boards)."""
    per, all_matches, n = {}, [], 0
    for name, d, sc in sets:
        log(f"[{name}] {d}")
        per[name] = _run_set(model, ck, d, sc, conf, vis_limit if vis_dir else 0, log)
        all_matches += per[name][0]
        n += per[name][2]
    combined = compute_metrics(accumulate(all_matches), threshold) if all_matches else None
    t = combined["threshold"] if combined else (threshold if threshold is not None else ck.get("threshold") or 0.25)
    per_metrics = {name: compute_metrics(accumulate(m), t) for name, (m, _, _) in per.items() if m}
    if vis_dir:
        Path(vis_dir).mkdir(parents=True, exist_ok=True)
        for name, (_, vq, _) in per.items():
            for key, img, mask, preds in vq:
                save_overlay(Path(vis_dir) / f"{key}_pred.png", img, mask, [p for p in preds if p["score"] >= t])
    return combined, per_metrics, n


def evaluate(model, ck, data_dir, input_scale=1.0, threshold=None, conf=0.001, vis_dir=None, vis_limit=0, log=print):
    combined, _, n = evaluate_sets(model, ck, [("data", data_dir, input_scale)], threshold, conf, vis_dir, vis_limit, log)
    return combined, n


# ------------------------------------------------------------------------------------------------------------- plots
def colour_layer(img, insts, alpha=0.45):
    over, paint = img.copy(), np.zeros(img.shape[:2], bool)
    for p in insts:
        h, w = p["mask"].shape
        sl = (slice(p["y"], p["y"] + h), slice(p["x"], p["x"] + w))
        over[sl][p["mask"]] = BGR[p["cls"]]
        paint[sl] |= p["mask"]
    out = img.copy()
    out[paint] = (alpha * over[paint] + (1 - alpha) * img[paint]).astype(np.uint8)
    return out


def save_overlay(path, img, mask, preds, max_side=2400):
    panels = [colour_layer(img, preds)]
    titles = [f"Prediction ({len(preds)} instances)"]
    gts = gt_instances(mask) if mask is not None else []
    if mask is not None:
        panels.append(colour_layer(img, gts))
        titles.append(f"Ground truth ({len(gts)} instances)")
    s = min(1.0, max_side / (img.shape[1] * len(panels)))
    panels = [cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for p in panels]
    for p, t in zip(panels, titles):
        cv2.putText(p, t, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
    present = sorted({p["cls"] for p in preds} | {g["cls"] for g in gts})
    legend = np.full((34 * ((len(present) + 3) // 4) + 10, sum(p.shape[1] for p in panels), 3), 255, np.uint8)
    for k, c in enumerate(present):
        x, y = 10 + (k % 4) * (legend.shape[1] // 4), 10 + (k // 4) * 34
        cv2.rectangle(legend, (x, y), (x + 24, y + 24), BGR[c], -1)
        cv2.putText(legend, NAMES[c], (x + 32, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([np.hstack(panels), legend]))


def save_metric_plots(metrics, out_dir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = metrics["curves"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].plot(c["t"], c["P"], label="P(t)"), ax[0].plot(c["t"], c["R"], label="R(t)"), ax[0].plot(c["t"], c["F1"], label="F1(t)", lw=2.5)
    ax[0].axvline(metrics["threshold"], color="k", ls="--", label=f"t* = {metrics['threshold']:.2f}")
    ax[0].set(xlabel="confidence threshold t", ylabel="macro score (IoU 0.5)", title=f"{tag}: P/R/F1 vs threshold"), ax[0].grid(alpha=.3), ax[0].legend()
    ax[1].plot(c["PR_recall"], c["PR_precision"], lw=2)
    ax[1].set(xlabel="recall", ylabel="precision", title=f"{tag}: macro PR curve (IoU 0.5), AP50 = {metrics['AP50']:.3f}", xlim=(0, 1), ylim=(0, 1.02)), ax[1].grid(alpha=.3)
    plt.tight_layout(), plt.savefig(out_dir / f"{tag}_threshold_and_pr_curves.png", dpi=150), plt.close()
    pc = sorted(metrics["per_class"], key=lambda d: -d["n_gt"])
    x = np.arange(len(pc))
    fig, ax = plt.subplots(figsize=(max(10, 0.6 * len(pc)), 5))
    for k, (key, lab) in enumerate([("AP50", "AP50"), ("AP50_95", "AP@[.5:.95]"), ("F1", f"F1 @ t*")]):
        ax.bar(x + (k - 1) * 0.27, [d[key] for d in pc], 0.27, label=lab)
    ax.set_xticks(x, [f"{d['class']}\n(n={d['n_gt']})" for d in pc], rotation=60, ha="right", fontsize=8)
    ax.set(ylim=(0, 1), ylabel="score", title=f"{tag}: class-wise mask AP / F1 (S_seg = {metrics['S_seg']:.3f})"), ax.legend(), ax.grid(axis="y", alpha=.3)
    plt.tight_layout(), plt.savefig(out_dir / f"{tag}_classwise_ap_f1.png", dpi=150), plt.close()


def strip_for_json(metrics):
    return {k: v for k, v in metrics.items() if k not in ("curves",)} if metrics else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/best_segment.ckpt")
    ap.add_argument("--data", required=True, nargs="+", help="one or more board folders (images + optional masks/)")
    ap.add_argument("--out", default="results/segmentation")
    ap.add_argument("--input_scale", type=float, nargs="+", default=[1.0],
                    help="scale of the supplied images vs the boards the model expects at work scale, per --data folder "
                         "(raw Graph-F boards: 1.0; prepared boards/ folders: 0.5, i.e. no resizing)")
    ap.add_argument("--threshold", type=float, default=None, help="confidence threshold (default: frozen t* in the checkpoint)")
    ap.add_argument("--vis", type=int, default=8, help="number of boards per folder to save overlays for")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    scales = args.input_scale * len(args.data) if len(args.input_scale) == 1 else args.input_scale
    assert len(scales) == len(args.data), "give one --input_scale or one per --data folder"

    model, ck = load_model(args.ckpt, args.device)
    t = args.threshold if args.threshold is not None else ck.get("threshold")
    assert t is not None, "no threshold given and none frozen in the checkpoint"
    total, trainable = count_params(model)
    print(f"{ck['config_name']}: {ck['mode']} mode, {total:,} params ({trainable:,} trainable), t* = {t:.3f}")
    out = Path(args.out)
    sets = [(Path(d).name, d, sc) for d, sc in zip(args.data, scales)]
    metrics, per, n = evaluate_sets(model, ck, sets, threshold=t, vis_dir=out, vis_limit=args.vis)
    if metrics:
        save_metric_plots(metrics, out, args.tag)
        report = {"config_name": ck["config_name"], "checkpoint": str(args.ckpt), "boards": n, "total_params": total,
                  "trainable_params": trainable, "metrics": strip_for_json(metrics),
                  "metrics_per_folder": {k: strip_for_json(v) for k, v in per.items()}}
        json.dump(report, open(out / f"{args.tag}_metrics.json", "w"), indent=2)
        print(" | ".join(f"{k}={metrics[k]:.4f}" for k in ("AP50", "mAP_50_95", "F1_mask", "S_seg", "threshold")))
        for k, v in per.items():
            print(f"  {k}: S_seg={v['S_seg']:.4f} AP50={v['AP50']:.4f} mAP={v['mAP_50_95']:.4f} F1={v['F1_mask']:.4f}")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
