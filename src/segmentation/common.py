"""Shared constants for Exercise 2 (training side). inference_segmentation.py keeps its own copy on purpose:
the assignment requires the inference file to be standalone (external packages only)."""
import re
from pathlib import Path

# (code, display name, FPIC source mask RGB, assignment overlay hex); YOLO class index = position, canonical ID = index + 1
CLASSES = [
    ("R", "Resistor", (255, 0, 0), "#E53935"),
    ("C", "Capacitor", (255, 255, 0), "#1E88E5"),
    ("U", "Integrated Circuit (U)", (0, 234, 255), "#00ACC1"),
    ("Q", "Discrete Transistor", (170, 0, 255), "#8E24AA"),
    ("J", "Connector", (255, 127, 0), "#FB8C00"),
    ("L", "Inductor", (191, 255, 0), "#43A047"),
    ("RA", "Resistor Coil", (0, 149, 255), "#6D4C41"),
    ("D", "Diode", (106, 255, 0), "#D81B60"),
    ("RN", "Resistor Network", (0, 64, 255), "#3949AB"),
    ("TP", "Test Point", (237, 185, 185), "#C0CA33"),
    ("IC", "Integrated Circuit (IC)", (185, 215, 237), "#00897B"),
    ("P", "Plug", (231, 233, 185), "#FFB300"),
    ("CR", "Thyristor", (220, 185, 237), "#5E35B1"),
    ("M", "Motor", (185, 237, 224), "#039BE5"),
    ("BTN", "Button", (143, 35, 35), "#757575"),
    ("FB", "Ferrite Bead", (35, 98, 143), "#FDD835"),
    ("CRA", "CRA", (143, 106, 35), "#212121"),
    ("SW", "Switch (SW)", (107, 35, 143), "#7E57C2"),
    ("T", "Transformer", (79, 143, 35), "#F4511E"),
    ("F", "Fuse", (115, 115, 115), "#2E7D32"),
    ("V", "Vacuum Tube", (204, 204, 204), "#283593"),
    ("LED", "Light Emitting Diode", (245, 130, 48), "#7CB342"),
    ("S", "Switch (S)", (220, 190, 255), "#546E7A"),
    ("QA", "QA", (170, 255, 195), "#C2185B"),
    ("JP", "Jumper Link", (255, 250, 200), "#F9A825"),
]
NAMES = [f"{name} ({code})" if f"({code})" not in name else name for code, name, _, _ in CLASSES]
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

EXERCISE_ROOT = Path(__file__).resolve().parents[2]


def board_key(path):
    """pcb_100b_cc_34_image.png / pcb_100b_cc_34_mask.png / pcb_100b_cc_34.png -> pcb_100b_cc_34"""
    return re.sub(r"_(image|img|mask|masks|seg|segmentation)$", "", Path(path).stem.lower())


def pcb_group(key):
    """pcb_9f_cc_10 -> pcb_9f: the _cc_N images are crops of one physical board and must stay in one split."""
    return re.sub(r"_cc_\d+$", "", key)


def s_seg(ap50, map50_95, f1):
    return 0.20 * ap50 + 0.50 * map50_95 + 0.30 * f1


# ---- Graph-W (WACV 2019 PCB) VOC labels -> canonical classes; same rule as src/classification/train_classification.py
_CODE2IDX = {c: i for i, (c, _, _, _) in enumerate(CLASSES)}
TYPE2CODE = {"resistor": "R", "capacitor": "C", "resistor network": "RN", "connector": "J",
             "inductor": "L", "diode": "D", "transistor": "Q", "ic": "U", "led": "LED",
             "switch": "SW", "fuse": "F", "transformer": "T", "button": "BTN",
             "jumper": "JP", "plug": "P", "motor": "M", "thyristor": "CR", "test point": "TP"}
IGNORE_TYPES = {"text", "component text", "pads", "pins"}   # not components -> void


def map_voc_label(name):
    """'resistor R10' / '"emi filter" EM5' -> class index, or None (void / unmapped). Designator prefix wins."""
    name = name.strip()
    if name.startswith('"'):
        end = name.index('"', 1)
        typ, des = name[1:end].lower(), name[end + 1:].strip()
    else:
        typ, _, des = name.partition(" ")
        typ, des = typ.lower(), des.strip()
    if typ in IGNORE_TYPES:
        return None
    m = re.match(r"[A-Za-z]+", des)
    if m and m.group(0).upper() in _CODE2IDX:
        return _CODE2IDX[m.group(0).upper()]
    return _CODE2IDX[TYPE2CODE[typ]] if typ in TYPE2CODE else None


def w_group(key):
    """ACM-109_Bottom / ML450_Top2 -> acm-109 / ml450: all photos of one board stay in one train/val side."""
    return re.sub(r"[_-](top|bottom|front|back)\d*$", "", key.lower())
