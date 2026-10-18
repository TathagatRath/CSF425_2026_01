"""Convert Graph-F RGB class masks into PASCAL-VOC .xml files (one per board).

Usage (Kaggle/Colab):
    python scripts/graphf_masks_to_voc.py --root /kaggle/input/<graph_f> --out /kaggle/working/graph_f_voc

Expects <root>/{train,test}/{images,masks}/; images and masks are paired by board id
(the stem without _mask/_image/... suffixes). Writes <out>/<split>/<board>.xml next to a
symlink (or copy) of the board image, so src/classification/train_classification.py can
load it directly with --train_root <out>/train --test_root <out>/test.

Masks use the original FPIC palette from PCBSegClassNet create_mask.py, NOT the assignment
overlay colours. Masks encode class only, so each 8-connected region of one colour becomes
one object: touching same-class parts merge, and a part partly painted over by a later
polygon can split. Unknown mask colours are treated as void and logged in issues.csv.

Component sizes: size_report.md and sizes.csv record each class's region sizes per board.
Pixel sizes depend on each board's image resolution, and one class spans several package sizes
even on one board, so a region's size alone cannot tell one large part from several touching
small ones. Checked on the real Graph-F train masks, size-based splitting flagged mostly single
larger packages, so regions are not split.
"""
import argparse, csv, os, shutil, time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# (code, FPIC source mask RGB, assignment overlay hex) -- order defines class id (index + 1)
CLASSES = [
    ("R", (255, 0, 0), "#E53935"), ("C", (255, 255, 0), "#1E88E5"),
    ("U", (0, 234, 255), "#00ACC1"), ("Q", (170, 0, 255), "#8E24AA"),
    ("J", (255, 127, 0), "#FB8C00"), ("L", (191, 255, 0), "#43A047"),
    ("RA", (0, 149, 255), "#6D4C41"), ("D", (106, 255, 0), "#D81B60"),
    ("RN", (0, 64, 255), "#3949AB"), ("TP", (237, 185, 185), "#C0CA33"),
    ("IC", (185, 215, 237), "#00897B"), ("P", (231, 233, 185), "#FFB300"),
    ("CR", (220, 185, 237), "#5E35B1"), ("M", (185, 237, 224), "#039BE5"),
    ("BTN", (143, 35, 35), "#757575"), ("FB", (35, 98, 143), "#FDD835"),
    ("CRA", (143, 106, 35), "#212121"), ("SW", (107, 35, 143), "#7E57C2"),
    ("T", (79, 143, 35), "#F4511E"), ("F", (115, 115, 115), "#2E7D32"),
    ("V", (204, 204, 204), "#283593"), ("LED", (245, 130, 48), "#7CB342"),
    ("S", (220, 190, 255), "#546E7A"), ("QA", (170, 255, 195), "#C2185B"),
    ("JP", (255, 250, 200), "#F9A825"),
]
assert len({rgb for _, rgb, _ in CLASSES}) == 25
UNKNOWN = 255
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SUFFIXES = ("_image", "_mask", "_masks", "_segmentation", "_seg")

_LUT = None  # packed 24-bit RGB -> class id (0 = background, 255 = unknown); built per worker


def lut():
    global _LUT
    if _LUT is None:
        _LUT = np.full(1 << 24, UNKNOWN, np.uint8)
        _LUT[0] = 0
        for i, (_, (r, g, b), _) in enumerate(CLASSES, 1):
            _LUT[(r << 16) | (g << 8) | b] = i
    return _LUT


def board_key(path):
    s = path.stem.lower()
    for suffix in SUFFIXES:
        if s.endswith(suffix):
            return s[:-len(suffix)]
    return s


def get_pairs(root, split):
    sdir = root / split
    idir = sdir / "images" if (sdir / "images").is_dir() else sdir  # graph-f-pcb-voc keeps boards directly in <split>/
    mdir = sdir / "masks"
    assert idir.is_dir() and mdir.is_dir(), (idir, mdir)
    listing = lambda d: sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    masks = {}
    for m in listing(mdir):
        if m.suffix.lower() in (".jpg", ".jpeg"):
            print(f"WARNING: lossy mask {m.name}; colours will not match the palette exactly")
        if board_key(m) in masks:
            raise ValueError(f"Duplicate mask for {board_key(m)}")
        masks[board_key(m)] = m
    imgs = listing(idir)
    pairs = [(im, masks[board_key(im)]) for im in imgs if board_key(im) in masks]
    missing = [im.name for im in imgs if board_key(im) not in masks]
    print(f"{split}: images={len(imgs)} masks={len(masks)} paired={len(pairs)} missing={len(missing)}"
          + (f" e.g. {missing[:5]}" if missing else ""))
    return pairs


def components(mask_rgb, min_area):
    """Return (objects, sizes, unknown).

    objects = [(class_id, x1, y1, x2, y2, area)] (VOC, inclusive).
    sizes = [(class_id, regions, area_p10, area_p50, area_p90, short_side_p50, long_side_p50)] per class
    present on the board; short/long side = min/max(w, h), so rotated parts match.
    """
    m = mask_rgb.astype(np.uint32)
    code = (m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]
    ids = lut()[code]
    unknown = {}
    if (ids == UNKNOWN).any():
        vals, counts = np.unique(code[ids == UNKNOWN], return_counts=True)
        unknown = {(int(v) >> 16, (int(v) >> 8) & 255, int(v) & 255): int(c) for v, c in zip(vals, counts)}
    objects, sizes = [], []
    for cid in np.flatnonzero(np.bincount(ids.ravel(), minlength=256)[1:len(CLASSES) + 1]) + 1:
        cid = int(cid)
        n, _, stats, _ = cv2.connectedComponentsWithStats((ids == cid).view(np.uint8), connectivity=8)
        regions = [s for s in stats[1:n].tolist() if s[4] >= min_area]
        if not regions:
            continue
        objects += [(cid, x, y, x + w - 1, y + h - 1, area) for x, y, w, h, area in regions]
        r = np.asarray(regions, float)
        sizes.append((cid, len(regions), *np.percentile(r[:, 4], [10, 50, 90]).tolist(),
                      float(np.median(r[:, 2:4].min(1))), float(np.median(r[:, 2:4].max(1)))))
    return objects, sizes, unknown


def write_voc(path, image_name, shape, objects):
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = image_name
    size = ET.SubElement(root, "size")
    for tag, v in zip(("width", "height", "depth"), (shape[1], shape[0], 3)):
        ET.SubElement(size, tag).text = str(v)
    ET.SubElement(root, "segmented").text = "0"
    for cid, x1, y1, x2, y2, *_ in objects:
        o = ET.SubElement(root, "object")
        # "component <code>" -> map_label() resolves the class from the designator prefix
        ET.SubElement(o, "name").text = f"component {CLASSES[cid - 1][0]}"
        ET.SubElement(o, "pose").text = "Unspecified"
        ET.SubElement(o, "truncated").text = "0"
        ET.SubElement(o, "difficult").text = "0"
        b = ET.SubElement(o, "bndbox")
        for tag, v in zip(("xmin", "ymin", "xmax", "ymax"), (x1, y1, x2, y2)):
            ET.SubElement(b, tag).text = str(v)
    if hasattr(ET, "indent"):  # Python 3.9+
        ET.indent(root, "\t")
    ET.ElementTree(root).write(path, encoding="utf-8")


def link_or_copy(src, dst, copy=False):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not copy:
        try:
            return os.symlink(src.resolve(), dst)
        except OSError:
            pass
    shutil.copy2(src, dst)


def process(job):
    split, image_path, mask_path, out, opts = job
    board = board_key(image_path)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if mask is None:
        return split, board, [], [], [("unreadable mask", str(mask_path))]
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    # only the header is needed for the size check unless we draw overlays
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if opts.overlays else None
    shape = img.shape[:2] if img is not None else _image_size(image_path)
    if shape != mask.shape[:2]:
        return split, board, [], [], [("size mismatch", f"image {shape} vs mask {mask.shape[:2]}")]
    objects, sizes, unknown = components(mask, opts.min_area)
    issues = []
    if unknown:
        top = sorted(unknown.items(), key=lambda kv: -kv[1])[:10]
        issues.append(("unknown colours (void)", f"{sum(unknown.values())} px; top {top}"))
        if opts.strict:
            return split, board, [], [], issues + [("skipped", "--strict")]
    dst_img = out / split / f"{board}{image_path.suffix.lower()}"
    link_or_copy(image_path, dst_img, opts.copy_images)
    if opts.copy_images:  # self-contained output (e.g. on Google Drive): keep the masks for segmentation
        link_or_copy(mask_path, out / split / "masks" / f"{board}_mask.png", copy=True)
    write_voc(out / split / f"{board}.xml", dst_img.name, mask.shape, objects)
    if img is not None:
        for cid, x1, y1, x2, y2, *_ in objects:
            h = CLASSES[cid - 1][2]
            cv2.rectangle(img, (x1, y1), (x2, y2), (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)), 2)
        cv2.imwrite(str(out / "overlays" / split / f"{board}_boxes.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return split, board, objects, sizes, issues


def _image_size(path):
    from PIL import Image  # reads only the header, avoids decoding the full board
    with Image.open(path) as im:
        return im.size[1], im.size[0]


def write_size_report(path, sizes):
    """Markdown summary of per-class component sizes, one table per split."""
    lines = [
        "# Graph-F component sizes", "",
        "Generated by `scripts/graphf_masks_to_voc.py` from the class masks; one region = one 8-connected "
        "area of a class colour. Pixel sizes depend on each board's image resolution, so sizes are first "
        "summarised per board and the columns show the spread of those per-board values. Short/long side = "
        "min/max(w, h), so rotated parts match. **Within-board p90/p10** is the ratio between a class's "
        "larger and smaller regions on the same board: values well above 1 mean several package sizes, "
        "which is why size alone cannot separate touching parts from one larger part. "
        "Per-board values are in `sizes.csv`.", "",
    ]
    for split in dict.fromkeys(s[0] for s in sizes):
        lines += [f"## {split}", "",
                  "| ID | Class | Boards | Regions | Median area px [p10-p90 across boards] "
                  "| Short x long side px | Within-board p90/p10 area (median) |",
                  "|---:|---|---:|---:|---|---|---:|"]
        for cid, (code, _, _) in enumerate(CLASSES, 1):
            rows = [s for s in sizes if s[0] == split and s[2] == cid]
            if not rows:
                continue
            med = [s[5] for s in rows]
            spread = [s[6] / max(s[4], 1) for s in rows if s[3] >= 3]
            lines.append(f"| {cid} | {code} | {len(rows)} | {sum(s[3] for s in rows)} "
                         f"| {np.median(med):.0f} [{np.percentile(med, 10):.0f}-{np.percentile(med, 90):.0f}] "
                         f"| {np.median([s[7] for s in rows]):.0f} x {np.median([s[8] for s in rows]):.0f} "
                         f"| {f'{np.median(spread):.1f}' if spread else '-'} |")
        lines.append("")
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Graph-F root containing train/ and test/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--min_area", type=int, default=5, help="drop regions smaller than this (px)")
    ap.add_argument("--strict", action="store_true", help="skip boards containing unknown mask colours")
    ap.add_argument("--overlays", action="store_true", help="save box overlays in the assignment palette")
    ap.add_argument("--copy_images", action="store_true",
                    help="copy images and masks instead of symlinking (self-contained output, e.g. Google Drive)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    pairs = {s: get_pairs(root, s) for s in args.splits}
    if {"train", "test"} <= pairs.keys():
        overlap = {board_key(i) for i, _ in pairs["train"]} & {board_key(i) for i, _ in pairs["test"]}
        assert not overlap, f"Train/test board overlap: {sorted(overlap)[:5]}"
    for s in args.splits:
        (out / s / "masks" if args.copy_images else out / s).mkdir(parents=True, exist_ok=True)
        if args.overlays:
            (out / "overlays" / s).mkdir(parents=True, exist_ok=True)

    jobs = [(s, i, m, out, args) for s in args.splits for i, m in pairs[s]]
    counts, boards, issues, sizes = Counter(), [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (split, board, objects, board_sizes, board_issues) in enumerate(ex.map(process, jobs, chunksize=1), 1):
            boards.append((split, board, len(objects)))
            issues += [(split, board, *iss) for iss in board_issues]
            sizes += [(split, board, *z) for z in board_sizes]
            counts.update((split, cid) for cid, *_ in objects)
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} boards, {time.time() - t0:.0f}s")

    def dump(name, header, rows):
        with open(out / name, "w", newline="") as f:
            csv.writer(f).writerows([header, *rows])
    dump("boards.csv", ["split", "board", "objects"], boards)
    dump("issues.csv", ["split", "board", "issue", "detail"], issues)
    dump("class_distribution.csv", ["class_id", "code", *args.splits],
         [[i, c, *(counts[(s, i)] for s in args.splits)] for i, (c, _, _) in enumerate(CLASSES, 1)])
    dump("sizes.csv", ["split", "board", "class_id", "code", "regions", "area_p10_px", "area_p50_px", "area_p90_px",
                       "short_side_p50_px", "long_side_p50_px"],
         [(s, b, cid, CLASSES[cid - 1][0], n, *(round(v) for v in rest)) for s, b, cid, n, *rest in sizes])
    write_size_report(out / "size_report.md", sizes)
    print(f"Done: {len(boards)} boards, {sum(counts.values())} objects, {len(issues)} issues "
          f"in {time.time() - t0:.0f}s -> {out}")
    if issues:
        print(f"Review {out / 'issues.csv'}")


if __name__ == "__main__":
    main()
