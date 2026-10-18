"""Ultralytics extensions for Exercise 2 (verified against ultralytics==8.4.180).

* HighResProto384: YOLOv8 proto head (stride 4) -> 2x bilinear + zero-initialised depthwise-separable residual
  refinement (stride 2). Injected in get_model(), i.e. *before* the optimizer and EMA are built, so the new layers
  are trained and EMA-tracked (injecting from a callback after the optimizer exists leaves them frozen at zero).
* SSegTrainer: validation fitness (best.pt, early stopping) = the assignment metric
  S_seg = 0.20 AP50 + 0.50 mAP50:95 + 0.30 F1_mask on the in-training validation set.
* Validator patch: generic in args.mask_ratio (stock Ultralytics hardcodes 4); ratio 4 behaves exactly as stock.

Lives in a module (not __main__) so Ultralytics checkpoints pickle as hires_seg.HighResProto384.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.models.yolo.segment.val import SegmentationValidator
from ultralytics.utils import ops

from common import s_seg


class HighResProto384(nn.Module):
    """Proto head at stride 2 (384x384 prototypes for a 768 input)."""

    def __init__(self, orig_proto, c_proto=32):
        super().__init__()
        self.cv1, self.upsample, self.cv2, self.cv3 = orig_proto.cv1, orig_proto.upsample, orig_proto.cv2, orig_proto.cv3
        self.refine_dw = nn.Conv2d(c_proto, c_proto, 3, padding=1, groups=c_proto, bias=False)
        self.refine_bn = nn.BatchNorm2d(c_proto)
        self.act = nn.SiLU(inplace=True)
        self.refine_pw = nn.Conv2d(c_proto, c_proto, 1, bias=True)
        nn.init.zeros_(self.refine_pw.weight)  # starts as a pure bilinear upsample of the pretrained protos
        nn.init.zeros_(self.refine_pw.bias)

    def forward(self, x):
        p = self.cv3(self.cv2(self.upsample(self.cv1(x))))
        base = F.interpolate(p, scale_factor=2.0, mode="bilinear", align_corners=False)
        return torch.clamp(base + self.refine_pw(self.act(self.refine_bn(self.refine_dw(base)))), -15.0, 15.0)


def patch_model(model):
    head = model.model[-1]
    if not isinstance(head.proto, HighResProto384):
        head.proto = HighResProto384(head.proto, c_proto=head.nm)
    return model


def _ratio(self):
    return int(getattr(self.args, "mask_ratio", 4) or 4)


def _postprocess(self, preds):
    proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
    preds = super(SegmentationValidator, self).postprocess(preds[0])
    imgsz = [_ratio(self) * x for x in proto.shape[2:]]
    for i, pred in enumerate(preds):
        coefficient = pred.pop("extra")
        pred["masks"] = self.process(proto[i], coefficient, pred["bboxes"], shape=imgsz)
    return preds


def _prepare_batch(self, si, batch):
    pb = super(SegmentationValidator, self)._prepare_batch(si, batch)
    nl = pb["cls"].shape[0]
    if self.args.overlap_mask:
        masks = batch["masks"][si]
        idx = torch.arange(1, nl + 1, device=masks.device).view(nl, 1, 1)
        masks = (masks == idx).float()
    else:
        masks = batch["masks"][batch["batch_idx"] == si]
    if nl:
        r = _ratio(self)
        size = [s if self.process is ops.process_mask_native else s // r for s in pb["imgsz"]]
        if list(masks.shape[1:]) != size:
            masks = F.interpolate(masks[None], size, mode="bilinear", align_corners=False)[0].gt_(0.5)
    pb["masks"] = masks
    return pb


if not getattr(SegmentationValidator, "_hires_patched", False):
    SegmentationValidator.postprocess, SegmentationValidator._prepare_batch = _postprocess, _prepare_batch
    SegmentationValidator._hires_patched = True


class SSegTrainer(SegmentationTrainer):
    """SegmentationTrainer whose fitness is S_seg (macro mask F1 at Ultralytics' max-F1 confidence)."""

    hires_proto = False

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        return patch_model(model) if self.hires_proto else model

    def validate(self):
        metrics = self.validator(self)
        if metrics is None:
            return None, None
        metrics.pop("fitness", None)
        ap50, map95 = metrics.get("metrics/mAP50(M)", 0.0), metrics.get("metrics/mAP50-95(M)", 0.0)
        try:
            f1 = float(np.mean(self.validator.metrics.seg.f1))
        except Exception:
            p, r = metrics.get("metrics/precision(M)", 0.0), metrics.get("metrics/recall(M)", 0.0)
            f1 = 2 * p * r / (p + r + 1e-9)
        s = s_seg(ap50, map95, f1)
        if not math.isfinite(s):
            s = 0.0
        metrics["metrics/F1(M)"], metrics["metrics/S_seg"] = f1, s
        if self.best_fitness is None or self.best_fitness < s:
            self.best_fitness = s
        return metrics, s


class HiResSegTrainer(SSegTrainer):
    hires_proto = True
