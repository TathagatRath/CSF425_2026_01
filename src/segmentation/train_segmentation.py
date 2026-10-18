"""Train and evaluate one Exercise 2 trial.

    python src/segmentation/train_segmentation.py --config configs/trial2_tiled.yaml --data_root <prepared data>

Steps: Ultralytics training (fitness = S_seg on the in-training validation set) -> export a plain checkpoint
(architecture + state_dict + inference settings, loadable by inference_segmentation.py alone) -> board-level evaluation
on the validation boards, where the confidence threshold t* is chosen -> one evaluation of the official test boards at
the frozen t* -> results/segmentation/trials/<config_name>.json + plots. Test data is never used for training,
checkpoint selection or threshold selection.
"""
import argparse, json, shutil, sys
from pathlib import Path

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXERCISE_ROOT  # noqa: E402
from hires_seg import SSegTrainer, HiResSegTrainer  # noqa: E402

sys.path.insert(0, str(EXERCISE_ROOT))
import inference_segmentation as inf  # noqa: E402

LOSS_TERMS = ("box", "seg", "cls", "dfl")
OFFICIAL_TRAIN_BOARDS = 37 + 115   # Graph-W + Graph-F official train boards (assignment table) -> data_ratio r_i


def export_checkpoint(best_pt, cfg, dst):
    ck = torch.load(best_pt, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
    plain = {
        "format": "csf425-seg-v1", "config_name": cfg["config_name"], "arch_yaml": model.yaml, "nc": 25,
        "names": inf.NAMES, "hires_proto": bool(cfg.get("hires_proto", False)), "state_dict": model.state_dict(),
        "mode": cfg["mode"], "imgsz": cfg["train"]["imgsz"], "tile": cfg.get("tile"), "tile_overlap": cfg.get("tile_overlap"),
        "work_scale": cfg["work_scale"], "nms_iou": cfg.get("nms_iou", 0.7), "threshold": None,
    }
    torch.save(plain, dst)
    return plain


def loss_history(run_dir):
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = df.columns.str.strip()
    for split in ("train", "val"):
        df[f"{split}/total_loss"] = sum(df[f"{split}/{t}_loss"] for t in LOSS_TERMS)
    return df


def plot_training(df, best_epoch, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    for ax, term in zip(axes.ravel()[:5], ("total",) + LOSS_TERMS):
        ax.plot(df["epoch"], df[f"train/{term}_loss"], label="train", lw=2, marker="o", ms=3)
        ax.plot(df["epoch"], df[f"val/{term}_loss"], label="val", lw=2, ls="--", marker="o", ms=3)
        ax.axvline(best_epoch, color="gray", ls=":", label=f"best epoch {best_epoch}")
        ax.set(title=f"{term} loss", xlabel="epoch"), ax.grid(alpha=.3), ax.legend()
    ax = axes.ravel()[5]
    for col, lab in (("metrics/mAP50(M)", "AP50 (mask)"), ("metrics/mAP50-95(M)", "mAP50:95 (mask)"),
                     ("metrics/F1(M)", "F1 (mask)"), ("metrics/S_seg", "S_seg")):
        if col in df:
            ax.plot(df["epoch"], df[col], label=lab, lw=2.5 if "S_seg" in col else 1.5, marker="o", ms=3)
    ax.axvline(best_epoch, color="gray", ls=":")
    ax.set(title="in-training validation (Ultralytics)", xlabel="epoch", ylim=(0, 1)), ax.grid(alpha=.3), ax.legend()
    fig.suptitle(title)
    plt.tight_layout(), plt.savefig(out_png, dpi=150), plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_root", required=True, help="output folder of prepare_data.py")
    ap.add_argument("--runs", default=str(EXERCISE_ROOT / "runs"))
    ap.add_argument("--epochs", type=int, help="override the config (e.g. for a smoke test)")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of training images (smoke tests only)")
    ap.add_argument("--eval_limit", type=int, default=0, help="evaluate only the first N val/test boards (smoke tests)")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run of this config from last.pt")
    ap.add_argument("--eval_only", action="store_true", help="skip training; export + evaluate the existing best.pt")
    ap.add_argument("--time_hours", type=float, help="training time budget; Ultralytics stops and saves when reached")
    ap.add_argument("--out_root", default=str(EXERCISE_ROOT), help="where results/ and checkpoints/ are written")
    ap.add_argument("--batch", type=int, help="override the config batch size (e.g. on smaller GPUs)")
    ap.add_argument("--workers", type=int, help="override dataloader workers (Colab has 2 CPUs)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    name, data_root = cfg["config_name"], Path(args.data_root)
    out_root = Path(args.out_root)
    results = out_root / "results" / "segmentation"
    (results / "trials").mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_args = dict(cfg["train"])
    if args.epochs:
        train_args["epochs"] = args.epochs
    for k in ("batch", "workers"):
        if getattr(args, k):
            train_args[k] = getattr(args, k)
    if args.time_hours:
        train_args["time"] = args.time_hours       # Ultralytics stops cleanly (and saves) when the budget is used
    if args.device is not None:
        train_args["device"] = args.device
    data_yaml = data_root / ("tiles.yaml" if cfg["mode"] == "tiled" else "whole.yaml")

    # 1) train (fitness = S_seg); the best-S_seg epoch is runs/<name>/weights/best.pt, last.pt is saved every epoch
    trainer_cls = HiResSegTrainer if cfg.get("hires_proto") else SSegTrainer
    run_dir = Path(args.runs) / name
    if not args.eval_only:
        from ultralytics import YOLO
        if args.resume:
            model = YOLO(str(run_dir / "weights" / "last.pt"))
            model.train(trainer=trainer_cls, resume=True)
        else:
            model = YOLO(cfg["base_weights"])
            model.train(trainer=trainer_cls, data=str(data_yaml), project=args.runs, name=name, exist_ok=True,
                        fraction=args.fraction, seed=cfg.get("seed", 42), deterministic=True, plots=True, **train_args)
    best_pt = run_dir / "weights" / "best.pt"
    assert best_pt.exists(), f"{best_pt} missing - train first"
    df = loss_history(run_dir)
    runtime = float(df["time"].iloc[-1]) if "time" in df else float("nan")   # training seconds, summed over resumes
    s_col = df["metrics/S_seg"] if "metrics/S_seg" in df else df["metrics/mAP50-95(M)"]
    best_row = df.loc[s_col.idxmax()]
    best_epoch = int(best_row["epoch"])
    df.to_csv(results / "trials" / f"{name}_history.csv", index=False)
    plot_training(df, best_epoch, results / f"{name}_training_curves.png", f"{name}: losses and validation metrics")

    # 2) plain checkpoint + board-level evaluation (t* on val, frozen for test)
    ckpt_path = ckpt_dir / f"{name}.ckpt"
    export_checkpoint(best_pt, cfg, ckpt_path)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.isdigit():
        device = f"cuda:{device}"
    net, ck = inf.load_model(ckpt_path, device)
    total, trainable = inf.count_params(net)
    boards = data_root / "boards"

    def board_sets(split):
        """Graph-F boards (+ Graph-W boards if prepared). Both are stored at the scale the model expects."""
        sets = []
        for tag, sub in (("graph_f", split), ("graph_w", f"w_{split}")):
            d = boards / sub
            if not (d / "images").is_dir() or not any((d / "images").iterdir()):
                continue
            if args.eval_limit:   # smoke tests: evaluate a subset through a temporary folder of links
                tmp = Path(args.runs) / name / f"_subset_{sub}"
                shutil.rmtree(tmp, ignore_errors=True)
                for x in ("images", "masks"):
                    (tmp / x).mkdir(parents=True)
                for key, ip, mp in inf.list_boards(d)[:args.eval_limit]:
                    (tmp / "images" / ip.name).symlink_to(ip.resolve())
                    (tmp / "masks" / mp.name).symlink_to(mp.resolve())
                d = tmp
            sets.append((tag, d, cfg["work_scale"]))
        return sets

    def run_eval(split, threshold):
        print(f"[{name}] board-level evaluation on {split}")
        m, per, _ = inf.evaluate_sets(net, ck, board_sets(split), threshold=threshold,
                                      vis_dir=results / "trials" / f"{name}_{split}_overlays", vis_limit=3)
        inf.save_metric_plots(m, results, f"{name}_{split}")
        for tag, pm in per.items():
            if len(per) > 1:
                inf.save_metric_plots(pm, results, f"{name}_{split}_{tag}")
        return m, per

    val_m, val_per = run_eval("val", None)
    t_star = val_m["threshold"]
    ck["threshold"] = t_star
    torch.save(ck, ckpt_path)                               # freeze t* inside the checkpoint
    test_m, test_per = run_eval("test", t_star)

    keep = ("AP50", "mAP_50_95", "F1_mask", "S_seg", "P", "R", "class_wise_AP50", "class_wise_AP50_95", "class_wise_F1")
    trim = lambda m: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k in keep}
    prep = json.load(open(data_root / "prepare_summary.json"))
    used = sum(prep.get(s, {}).get("boards", 0) for s in ("train", "val", "w_train", "w_val"))
    stats = {
        "config_name": name, "seed": cfg.get("seed", 42), "epochs": int(df["epoch"].max()), "best_epoch": best_epoch,
        "total_params": total, "trainable_params": trainable,
        "train_loss": round(float(best_row["train/total_loss"]), 6), "val_loss": round(float(best_row["val/total_loss"]), 6),
        "loss_terms_at_best_epoch": {f"{s}_{t}": round(float(best_row[f"{s}/{t}_loss"]), 6) for s in ("train", "val") for t in LOSS_TERMS},
        "val_metrics": trim(val_m), "test_metrics": trim(test_m),
        "val_metrics_per_dataset": {k: trim(v) for k, v in val_per.items()},
        "test_metrics_per_dataset": {k: trim(v) for k, v in test_per.items()},
        "threshold": round(t_star, 4),
        "data_ratio": round(used / OFFICIAL_TRAIN_BOARDS, 4), "runtime": round(runtime, 1), "checkpoint_name": ckpt_path.name,
        "description": cfg.get("description", ""), "mode": cfg["mode"], "base_weights": cfg["base_weights"],
        "train_args": train_args,
        "ultralytics_val_at_best_epoch": {k: round(float(best_row[k]), 4) for k in df.columns if k.startswith("metrics/")},
    }
    json.dump(stats, open(results / "trials" / f"{name}.json", "w"), indent=2)
    print(f"[{name}] VAL S_seg={val_m['S_seg']:.4f} (t*={t_star:.2f}) | TEST S_seg={test_m['S_seg']:.4f} "
          f"AP50={test_m['AP50']:.4f} mAP={test_m['mAP_50_95']:.4f} F1={test_m['F1_mask']:.4f} | {trainable:,} params")
    for tag, m in test_per.items():
        print(f"  test {tag}: S_seg={m['S_seg']:.4f} AP50={m['AP50']:.4f} mAP={m['mAP_50_95']:.4f} F1={m['F1_mask']:.4f}")

if __name__ == "__main__":
    main()
