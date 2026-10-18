"""Merge the per-trial results into segmentation_stats.json and pick the best checkpoint.

    python src/segmentation/report.py

The best trial is chosen by *validation* S_seg (test numbers are reported, never used for selection); its checkpoint
is copied to checkpoints/best_segment.ckpt. Also writes results/segmentation/trial_comparison.png and summary.md.
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import EXERCISE_ROOT  # noqa: E402

SCHEMA = ("config_name", "seed", "epochs", "total_params", "trainable_params", "train_loss", "val_loss", "val_metrics",
          "test_metrics", "threshold", "data_ratio", "runtime", "checkpoint_name")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=str(EXERCISE_ROOT), help="folder holding results/ and checkpoints/")
    root = Path(ap.parse_args().out_root)
    res = root / "results" / "segmentation"
    trials = [json.load(open(p)) for p in sorted((res / "trials").glob("*.json"))]
    assert trials, f"no trial results in {res / 'trials'} - run train_segmentation.py first"
    for t in trials:
        missing = [k for k in SCHEMA if k not in t]
        assert not missing, f"{t.get('config_name')}: missing keys {missing}"
    stats = [{**{k: t[k] for k in SCHEMA}, **{k: v for k, v in t.items() if k not in SCHEMA}} for t in trials]
    included = [t["config_name"] for t in stats]
    planned = sorted(p.stem for p in (EXERCISE_ROOT / "configs").glob("trial*.yaml"))
    not_run = [c for c in planned if c not in included]
    print(f"trials included in the selection: {included}")
    if not_run:
        print(f"trials WITHOUT results (not included, not estimated): {not_run}")
    json.dump({"included": included, "without_results": not_run, "selected_by": "validation S_seg"},
              open(res / "included_trials.json", "w"), indent=2)
    best = max(stats, key=lambda t: t["val_metrics"]["S_seg"])
    out = res / "segmentation_stats.json"
    json.dump(stats, open(out, "w"), indent=2)
    shutil.copy2(root / "checkpoints" / best["checkpoint_name"], root / "checkpoints" / "best_segment.ckpt")

    rows = ["| Trial | Trainable params | Epochs (best) | t* | Val S_seg | Test AP50 | Test mAP50:95 | Test F1 | Test S_seg "
            "| Test S_seg Graph-F | Test S_seg Graph-W (box masks) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in stats:
        v, s, per = t["val_metrics"], t["test_metrics"], t.get("test_metrics_per_dataset", {})
        pf = lambda k: f"{per[k]['S_seg']:.4f}" if k in per else "-"
        rows.append(f"| {t['config_name']}{' **(best)**' if t is best else ''} | {t['trainable_params']:,} | {t['epochs']} "
                    f"({t.get('best_epoch', '-')}) | {t['threshold']:.2f} | {v['S_seg']:.4f} | {s['AP50']:.4f} | "
                    f"{s['mAP_50_95']:.4f} | {s['F1_mask']:.4f} | {s['S_seg']:.4f} | {pf('graph_f')} | {pf('graph_w')} |")
    summary = ["# Exercise 2 results", "", "S_seg = 0.20 AP50 + 0.50 mAP50:95 + 0.30 F1_mask (board-level, masks at 0.5x "
               "board resolution; t* chosen on validation boards and frozen for test).", "", *rows, "",
               f"Trials included in the selection: {', '.join(included)}."
               + (f" Without results (not included, not estimated): {', '.join(not_run)}." if not_run else ""),
               f"Best trial (by validation S_seg): **{best['config_name']}** -> `checkpoints/best_segment.ckpt`.", ""]
    (res / "summary.md").write_text("\n".join(summary))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    keys = [("AP50", "AP50"), ("mAP_50_95", "mAP50:95"), ("F1_mask", "F1 mask"), ("S_seg", "S_seg")]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for a, split in zip(ax, ("val_metrics", "test_metrics")):
        for i, t in enumerate(stats):
            a.bar(x + (i - (len(stats) - 1) / 2) * 0.8 / len(stats), [t[split][k] for k, _ in keys], 0.8 / len(stats),
                  label=f"{t['config_name']} ({t['trainable_params'] / 1e6:.2f}M)")
        a.set_xticks(x, [lab for _, lab in keys]), a.set_title(split.replace("_", " ")), a.grid(axis="y", alpha=.3)
    ax[0].set_ylabel("score"), ax[1].legend(fontsize=8)
    plt.tight_layout(), plt.savefig(res / "trial_comparison.png", dpi=150), plt.close()
    print("\n".join(rows))
    print(f"\nbest: {best['config_name']} -> checkpoints/best_segment.ckpt | wrote {out}")


if __name__ == "__main__":
    main()
