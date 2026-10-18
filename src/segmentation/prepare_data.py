"""Build the Exercise 2 datasets from Graph-F boards + RGB class masks.

Accepted input layouts (auto-detected per split):
  * raw Graph-F split:        <root>/{train,test}/images/<board>_image.png + <root>/{train,test}/masks/<board>_mask.png
  * graph-f-pcb-voc dataset:  <root>/{train,test}/<board>.png              + <root>/{train,test}/masks/<board>_mask.png
  * Graph-W (optional, --graph_w): <root>/.../{train,test}/[<board>/]<board>.jpg + <board>.xml (PASCAL-VOC boxes only).
    Graph-W has no pixel masks, so each box is rendered as a filled rectangle (weak mask label; most parts are close to
    rectangular). Graph-W stays at native resolution: its parts are already about the size of Graph-F parts at 0.5x.

Outputs under --out:
  boards/{train,val,test}/{images,masks}/   Graph-F boards at --work_scale (default 0.5 of full resolution); used for
                                            the board-level evaluation in inference_segmentation.py
  boards/w_{train,val,test}/...             Graph-W boards (native resolution) with rendered box masks
  yolo_whole/{images,labels}/{train,val}/   whole boards, long side --whole_side, YOLO polygon labels (trial 1)
  yolo_tiles/{images,labels}/{train,val}/   --tile px tiles of the work-scale boards with --tile_overlap (trials 2-3)
  whole.yaml, tiles.yaml, split.json, data_mapping.json, prepare_summary.json

Validation is carved out of the official train split by *physical PCB* (pcb_9f_cc_6 / _cc_9 / ... are crops of one
board), matching how the official train/test split is grouped. The official test split is converted to boards only:
it never enters a YOLO training/validation set.
"""
import argparse, json, random, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import xml.etree.ElementTree as ET

from common import CLASSES, NAMES, IMAGE_EXTS, board_key, pcb_group, map_voc_label, w_group

LUT = np.full(1 << 24, 255, np.uint8)   # packed RGB -> class index 0..24, 254 = background, 255 = unknown
LUT[0] = 254
for _i, (_, _, (_r, _g, _b), _) in enumerate(CLASSES):
    LUT[(_r << 16) | (_g << 8) | _b] = _i


def class_map(mask_bgr):
    m = mask_bgr.astype(np.uint32)
    return LUT[(m[..., 2] << 16) | (m[..., 1] << 8) | m[..., 0]]


def find_pairs(root, split):
    sdir = root / split
    idir = sdir / "images" if (sdir / "images").is_dir() else sdir
    mdir = sdir / "masks"
    assert idir.is_dir() and mdir.is_dir(), f"expected images and masks/ under {sdir}"
    masks = {board_key(p): p for p in mdir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    imgs = sorted(p for p in idir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    pairs = [(board_key(p), p, masks[board_key(p)]) for p in imgs if board_key(p) in masks]
    missing = [p.name for p in imgs if board_key(p) not in masks]
    if missing:
        print(f"WARNING [{split}]: {len(missing)} images without mask skipped, e.g. {missing[:3]}")
    return pairs


def polygons(cls_map, min_area):
    """One polygon per 8-connected region of each class (masks carry no instance ids)."""
    out = []
    for c in np.unique(cls_map):
        if c >= len(CLASSES):
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats((cls_map == c).view(np.uint8), connectivity=8)
        for j in range(1, n):
            x, y, w, h, area = stats[j]
            if area < min_area:
                continue
            sub = (lab[y:y + h, x:x + w] == j).astype(np.uint8)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(cnts, key=cv2.contourArea)
            if len(cnt) > 8:
                cnt = cv2.approxPolyDP(cnt, max(0.5, 0.002 * cv2.arcLength(cnt, True)), True)
            pts = cnt.reshape(-1, 2).astype(np.float64) + [x, y]
            if len(pts) < 3:  # 1-2 px slivers: use the box corners
                pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float64)
            out.append((int(c), pts))
    return out


def write_labels(path, polys, w, h):
    lines = [f"{c} " + " ".join(f"{v:.6f}" for v in (np.clip(p / [w, h], 0, 1)).ravel()) for c, p in polys]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return Counter(c for c, _ in polys)


def tile_origins(length, tile, stride):
    if length <= tile:
        return [0]
    xs = list(range(0, length - tile + 1, stride))
    if xs[-1] != length - tile:
        xs.append(length - tile)
    return xs


def find_w_pairs(root, split):
    """Graph-W: every <stem>.xml under a folder named `split` with a same-stem image next to it."""
    dirs = [d for d in Path(root).rglob("*") if d.is_dir() and d.name.lower() == split]
    assert dirs, f"no '{split}' folder under {root}"
    pairs = []
    for d in dirs:
        for xml in sorted(d.rglob("*.xml")):
            img = next((xml.with_suffix(e) for e in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
                        if xml.with_suffix(e).exists()), None)
            if img is not None:
                pairs.append(("w_" + board_key(img), img, xml))
    return pairs


def render_box_mask(xml_path, shape):
    """FPIC-palette mask from VOC boxes: largest first (small parts stay on top), 1 px black border keeps touching
    boxes as separate regions. Returns (mask_bgr, n_boxes, Counter of unmapped names)."""
    boxes, unmapped = [], Counter()
    for o in ET.parse(xml_path).findall("object"):
        c, b = map_voc_label(o.findtext("name", "")), o.find("bndbox")
        if b is None:
            continue
        if c is None:
            if o.findtext("name", "").split(" ")[0].strip('"').lower() not in ("text", "component", "pads", "pins"):
                unmapped[o.findtext("name", "")] += 1
            continue
        x1, y1, x2, y2 = (int(round(float(b.findtext(k)))) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append((c, x1, y1, x2, y2))
    mask = np.zeros((*shape, 3), np.uint8)
    for c, x1, y1, x2, y2 in sorted(boxes, key=lambda b: -(b[3] - b[1]) * (b[4] - b[2])):
        r, g, bl = CLASSES[c][2]
        cv2.rectangle(mask, (x1, y1), (x2, y2), (bl, g, r), -1)
        cv2.rectangle(mask, (x1, y1), (x2, y2), (0, 0, 0), 1)
    return mask, len(boxes), unmapped


def process(job):
    split, yolo_split, key, img_path, label_path, kind, a = job
    out = Path(a["out"])
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return split, key, None, "unreadable image"
    unmapped = Counter()
    if kind == "w":
        mask, _, unmapped = render_box_mask(label_path, img.shape[:2])
    else:
        mask = cv2.imread(str(label_path), cv2.IMREAD_COLOR)
    if mask is None:
        return split, key, None, "unreadable mask"
    if img.shape[:2] != mask.shape[:2]:
        return split, key, None, f"size mismatch {img.shape[:2]} vs {mask.shape[:2]}"
    H, W = img.shape[:2]
    unknown = int((class_map(mask) == 255).sum())
    res = {"orig_hw": [H, W], "unknown_px": unknown, "whole": Counter(), "tiles": 0, "tile_inst": Counter(),
           "unmapped": unmapped}

    # boards at work scale (evaluation + source of tiles); Graph-W is used at native resolution
    s = a["work_scale"] if kind == "f" else 1.0
    wimg = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    wmask = cv2.resize(mask, (wimg.shape[1], wimg.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "boards" / split / "images" / f"{key}.jpg"), wimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / "boards" / split / "masks" / f"{key}_mask.png"), wmask)
    if yolo_split is None:
        return split, key, res, None
    board_split, split = split, yolo_split

    # whole boards (trial 1)
    sw = min(1.0, a["whole_side"] / max(H, W))
    gimg = cv2.resize(img, (round(W * sw), round(H * sw)), interpolation=cv2.INTER_AREA)
    gmask = cv2.resize(mask, (gimg.shape[1], gimg.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "yolo_whole" / "images" / split / f"{key}.jpg"), gimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
    res["whole"] = write_labels(out / "yolo_whole" / "labels" / split / f"{key}.txt",
                                polygons(class_map(gmask), a["min_area"]), gimg.shape[1], gimg.shape[0])

    # tiles of the work-scale board (trials 2-3)
    T, stride = a["tile"], a["tile"] - a["tile_overlap"]
    wcls = class_map(wmask)
    rng = random.Random(f"{a['seed']}-{key}")
    h, w = wcls.shape
    for ty in tile_origins(h, T, stride):
        for tx in tile_origins(w, T, stride):
            tcls = wcls[ty:ty + T, tx:tx + T]
            polys = polygons(tcls, a["min_area"])
            if not polys and rng.random() > a["keep_empty"]:
                continue
            name = f"{key}__{tx}_{ty}"
            cv2.imwrite(str(out / "yolo_tiles" / "images" / split / f"{name}.jpg"), wimg[ty:ty + T, tx:tx + T],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            res["tile_inst"] += write_labels(out / "yolo_tiles" / "labels" / split / f"{name}.txt", polys,
                                             tcls.shape[1], tcls.shape[0])
            res["tiles"] += 1
    return board_split, key, res, None


def write_yaml(path, root, train, val):
    lines = [f"path: {root}", f"train: {train}", f"val: {val}", "", f"nc: {len(NAMES)}", "names:"]
    lines += [f"  {i}: '{n}'" for i, n in enumerate(NAMES)]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Graph-F root containing train/ and test/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_fraction", type=float, default=0.15, help="share of train PCBs (groups) used for validation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work_scale", type=float, default=0.5, help="board scale for tiles and evaluation")
    ap.add_argument("--whole_side", type=int, default=1536, help="long side of whole-board images (trial 1)")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--tile_overlap", type=int, default=256)
    ap.add_argument("--keep_empty", type=float, default=0.15, help="fraction of component-free tiles kept")
    ap.add_argument("--min_area", type=int, default=4, help="drop mask regions smaller than this (px, after scaling)")
    ap.add_argument("--graph_w", help="optional Graph-W root (VOC boxes) added to training/validation/test")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)

    train_pairs, test_pairs = find_pairs(src, "train"), find_pairs(src, "test")
    groups = sorted({pcb_group(k) for k, _, _ in train_pairs})
    overlap = {pcb_group(k) for k, _, _ in test_pairs} & set(groups)
    assert not overlap, f"official train/test share PCBs: {sorted(overlap)[:5]}"
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n_val = max(1, round(args.val_fraction * len(groups)))
    val_groups = set(groups[:n_val])
    splits = {"train": [p for p in train_pairs if pcb_group(p[0]) not in val_groups],
              "val": [p for p in train_pairs if pcb_group(p[0]) in val_groups],
              "test": test_pairs}
    print({s: len(v) for s, v in splits.items()}, f"Graph-F boards; val PCBs: {sorted(val_groups)}")
    yolo_of = {"train": "train", "val": "val", "test": None}
    kinds = {s: "f" for s in splits}
    if args.graph_w:
        w_train, w_test = find_w_pairs(args.graph_w, "train"), find_w_pairs(args.graph_w, "test")
        wg = sorted({w_group(k) for k, _, _ in w_train})
        shared = sorted({w_group(k) for k, _, _ in w_test} & set(wg))
        if shared:   # the official Graph-W split puts some boards' other side in test; kept as given (official split)
            print(f"note: official Graph-W split has boards with one side in train and the other in test: {shared}")
        random.Random(args.seed).shuffle(wg)
        w_val = set(wg[:max(1, round(args.val_fraction * len(wg)))])
        splits |= {"w_train": [p for p in w_train if w_group(p[0]) not in w_val],
                   "w_val": [p for p in w_train if w_group(p[0]) in w_val], "w_test": w_test}
        yolo_of |= {"w_train": "train", "w_val": "val", "w_test": None}
        kinds |= {"w_train": "w", "w_val": "w", "w_test": "w"}
        print({s: len(splits[s]) for s in ("w_train", "w_val", "w_test")}, "Graph-W boards")

    for s in splits:
        for d in ("images", "masks"):
            (out / "boards" / s / d).mkdir(parents=True, exist_ok=True)
    for s in ("train", "val"):
        for ds in ("yolo_whole", "yolo_tiles"):
            for d in ("images", "labels"):
                (out / ds / d / s).mkdir(parents=True, exist_ok=True)

    opts = {k: getattr(args, k) for k in ("work_scale", "whole_side", "tile", "tile_overlap", "keep_empty", "min_area", "seed")}
    opts["out"] = str(out)
    jobs = [(s, yolo_of[s], k, ip, lp, kinds[s], opts) for s, items in splits.items() for k, ip, lp in items]
    unmapped_all = Counter()
    summary = defaultdict(lambda: {"boards": 0, "whole_instances": Counter(), "tiles": 0, "tile_instances": Counter()})
    problems, t0 = [], time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (s, key, res, err) in enumerate(ex.map(process, jobs), 1):
            if err:
                problems.append((s, key, err))
            else:
                summary[s]["boards"] += 1
                summary[s]["whole_instances"] += res["whole"]
                summary[s]["tiles"] += res["tiles"]
                summary[s]["tile_instances"] += res["tile_inst"]
                unmapped_all += res["unmapped"]
                if res["unknown_px"]:
                    problems.append((s, key, f"{res['unknown_px']} px with colours outside the palette (ignored)"))
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} boards ({time.time() - t0:.0f}s)")

    write_yaml(out / "whole.yaml", (out / "yolo_whole").resolve(), "images/train", "images/val")
    write_yaml(out / "tiles.yaml", (out / "yolo_tiles").resolve(), "images/train", "images/val")
    json.dump({s: [k for k, _, _ in v] for s, v in splits.items()} | {"val_pcb_groups": sorted(val_groups)},
              open(out / "split.json", "w"), indent=1)
    json.dump({str(i + 1): {"code": c, "name": NAMES[i], "yolo_index": i, "assignment_color": hx, "source_mask_rgb": list(rgb)}
               for i, (c, _, rgb, hx) in enumerate(CLASSES)}, open(out / "data_mapping.json", "w"), indent=2)
    summ = {s: {"boards": v["boards"], "tiles": v["tiles"],
                "whole_instances": sum(v["whole_instances"].values()), "tile_instances": sum(v["tile_instances"].values()),
                "whole_instances_per_class": {NAMES[c]: n for c, n in sorted(v["whole_instances"].items())}}
            for s, v in summary.items()}
    summ |= {"settings": {k: v for k, v in opts.items() if k != "out"} | {"graph_w": args.graph_w},
             "graph_w_unmapped_labels": dict(unmapped_all.most_common()), "problems": problems}
    json.dump(summ, open(out / "prepare_summary.json", "w"), indent=2)
    for s in splits:
        v = summ.get(s, {})
        print(f"[{s}] boards={v.get('boards')} tiles={v.get('tiles')} whole_instances={v.get('whole_instances')} "
              f"tile_instances={v.get('tile_instances')}")
    if problems:
        print(f"{len(problems)} problems, see prepare_summary.json; first: {problems[:3]}")
    print(f"Done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
