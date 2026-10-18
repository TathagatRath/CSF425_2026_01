# Exercise 2: PCB component instance segmentation (CS F425 Assignment I)

A separate pixel mask and a 25-class label for each component instance on Graph-F boards, using the canonical
FPIC-component taxonomy and the assignment colour palette (`data_mapping.json`).

> **Status: BLOCKED.** Pipeline code is written and was verified with CPU smoke runs (see *Verification*). Full GPU training has **not** been run: there is no `checkpoints/best_segment.ckpt` and no `results/segmentation/segmentation_stats.json` yet. No numbers are filled in until the steps below produce them.

> **Trials without results:** the final model is selected only among trials whose results exist when `report.py` runs. It prints the included trials, writes them to `results/segmentation/included_trials.json` and `summary.md`, and never estimates a missing trial. If trials 1 and 2 results are not in the output folder, the selection covers the remaining trial(s) only (possibly trial 3 alone).

## Layout

| Path | Purpose |
|---|---|
| `src/segmentation/prepare_data.py` | Graph-F boards + RGB masks → board, whole-image and tiled YOLO datasets, plus a validation split grouped by PCB |
| `src/segmentation/hires_seg.py` | HighResProto384 mask head, S_seg-fitness trainer, mask-ratio-aware validator patch (Ultralytics 8.4.180) |
| `src/segmentation/train_segmentation.py` | trains one trial, exports the plain checkpoint, picks t* on val, evaluates test once, writes JSON and plots |
| `src/segmentation/report.py` | merges trials → `results/segmentation/segmentation_stats.json`, best trial by **val** S_seg → `checkpoints/best_segment.ckpt` |
| `src/segmentation/inference_segmentation.py` | **standalone** inference: model construction, tiled/whole forward, merging, metrics, overlays |
| `scripts/run_segmentation.sh` | runs `inference_segmentation.py` with `checkpoints/best_segment.ckpt` |
| `scripts/prepare_data.sh`, `scripts/train_segmentation.sh` | data preparation; all three trials + report |
| `configs/trial*.yaml` | the three trial configurations |
| `notebooks/exercise2_colab.ipynb` | **Colab runner** (crash-safe: runs, checkpoints and results live on Google Drive) |
| `notebooks/exercise2_kaggle.ipynb` | Kaggle runner (clones the repo and calls the scripts) |
| `notebooks/reference/` | the team's original notebooks this exercise was built from |

## Data

- **Source:** Graph-F (GraphPCB, derived from FPIC). The official split is 115 train and 47 test boards. Either the
  `trath1010/graph-f-pcb-voc` Kaggle dataset or the raw `Graph-F_split` folder works as input.
- **Labels:** the masks use the original FPIC palette (PCBSegClassNet `create_mask.py`), mapped to class IDs through a
  fixed table, not by colour frequency. Each 8-connected region of a class colour is one instance (the masks carry no
  instance IDs). On these boards same-class parts rarely touch, so this is close to one region per part. See
  `graphf_size_report.md`.
- **Validation split:** carved out of the official train split by physical PCB. `pcb_9f_cc_6`, `pcb_9f_cc_9`, …
  are crops of one board (115 train images come from only 49 PCBs), and the official train/test split is grouped the
  same way. Seed 42 and 15% of PCBs gives 101 train boards and 14 val boards. The official test split is never used
  for training, checkpoint selection or threshold selection.
- **Scale:** boards are up to about 7900×5400 px. Masks are evaluated at 0.5× board resolution.
- **Graph-W (optional, `--graph_w`):** the WACV boards come with VOC boxes only, no masks. Each box is rendered as a
  filled rectangle in the FPIC palette, with a 1 px gap so touching parts stay separate. That makes a weak mask label,
  but most parts are close to rectangular. Labels are mapped with the same rule as the Exercise 1 classifier (designator
  prefix first, then type word; text, pads and pins are void). Graph-W stays at native resolution, because its parts
  are already about the size of Graph-F parts at 0.5×. It adds natural-colour boards: Graph-F images are false colour,
  so a Graph-F-only model would not work on normal photos. Validation is split by board (`_Top`/`_Bottom` stay
  together). Test metrics are reported for Graph-F, for Graph-W (against box masks) and for both combined.

## Trials

| Trial | Change | Why |
|---|---|---|
| `trial1_whole_baseline` | YOLOv8n-seg, whole board resized to 768 px, stock augmentation | baseline from `baselineVanilla_*`; at 768 px a resistor is only about 3×5 px |
| `trial2_tiled` | 1024 px tiles of 0.5× boards (256 px overlap); flips, no hue shift, mild scale jitter, copy-paste; `overlap_mask=False` | about 6× more pixels per part; augmentation matched to a fixed-scale, colour-coded domain |
| `trial3_tiled_hires` | trial 2 + **HighResProto384**: mask prototypes at stride 2, zero-initialised residual refinement, `mask_ratio=2` | sharper small-part masks for the mAP@[.5:.95] term; from `actualrun_fixed`, injected before the optimizer so it is actually trained |
| `trial4_tiled_hires_v8s` (optional) | trial 3 with YOLOv8s-seg (11.8M params) | E_i costs at most 0.05·log10(11.8/3.4) ≈ 2.7% for the larger model, so it wins whenever its S_seg is >3% higher; validation decides |

Trials 1–3 use YOLOv8n-seg (about 3.4M trainable parameters; the efficiency factor E_i rewards small models). All
trials use AdamW, FP32 (the notebooks hit FP16 NaNs on dense boards) and seed 42. `data_ratio` = boards used / 152
official train boards (37 Graph-W + 115 Graph-F): 1.0 with both datasets, and tiles add no new boards.

**Checkpoint selection:** during training, fitness (best.pt and early stopping) is S_seg on the in-training validation
set. After training, a board-level evaluation on the validation boards picks **t\* = argmax macro F1(t)**. That value
is frozen in the checkpoint and used unchanged for test.

**Tiled inference:** sliding 1024 px tiles. Same-class detections are merged across seams. Pieces cut by a seam are
united when their masks agree inside the shared box region, which restores large parts such as connectors. Duplicates
of uncut parts are dropped. Parts that only touch across a seam stay separate.

## Metrics (board level, identical for every trial)

`inference_segmentation.py` predicts complete boards and matches predictions to ground truth per class with greedy
COCO-style matching on mask IoU.

- **AP50 / mAP@[.5:.95]:** COCO 101-point interpolated AP, macro-averaged over the classes present in the evaluated split.
- **F1_mask:** macro F1 at IoU 0.5 and confidence ≥ t\*.
- **S_seg** = 0.20·AP50 + 0.50·mAP50:95 + 0.30·F1_mask.
- **Per trial:** class-wise AP50, AP50:95 and F1; P(t), R(t) and F1(t) for t ∈ [0, 1]; the macro PR curve; train/val
  curves for each loss term (box, seg, cls, dfl, total); in-training validation curves.

The Ultralytics validation numbers are kept in each trial's JSON (`ultralytics_val_at_best_epoch`) but are computed on
tiles or downscaled boards, so they are not comparable across trials. The board-level numbers are.

## How to run

**Colab (recommended):** open `notebooks/exercise2_colab.ipynb` and set `DRIVE_DIR` and `GRAPH_W_SRC`. Add a
`GITHUB_TOKEN` secret and choose a GPU runtime, then run all cells.

- **Saved continuously:** training writes to Drive (`last.pt` every epoch, `best.pt` on every validation S_seg
  improvement), and early stopping ends a trial after 20 epochs without improvement.
- **After a disconnect:** run all cells again. Finished trials are skipped, interrupted ones resume from `last.pt`,
  and trials that trained but were not evaluated are only evaluated.
- **Data:** Graph-F is downloaded without credentials. The prepared data is cached on Drive, so it is built only once.

**Kaggle:** import `notebooks/exercise2_kaggle.ipynb`, attach `trath1010/graph-f-pcb-voc` (and a Graph-W dataset), add a
`GITHUB_TOKEN` secret, choose a GPU and turn Internet on, then use **Save Version → Save & Run All (Commit)**.

- **12 h limit:** `SESSION_HOURS` splits the remaining time over the unfinished trials using Ultralytics `time=`
  budgets, so the run ends cleanly inside Kaggle's 12-hour cap.
- **Saved state:** everything is kept in `/kaggle/working/ex2_state`, which becomes the version's output.
- **To continue:** attach that output as an input and commit again. Finished trials are skipped and the others resume.

**Local / HPC (CUDA GPU):**

```bash
conda env create -f config.yml && conda activate csf425
bash scripts/prepare_data.sh /path/to/Graph-F_split          # -> data/graphf_seg (override with DATA_ROOT=...)
bash scripts/train_segmentation.sh                           # trials 1-3 + report.py (or name a single trial)
bash scripts/run_segmentation.sh                                     # best checkpoint on the test boards -> results/segmentation/
```

Useful `train_segmentation.py` options:

| Option | Effect |
|---|---|
| `--resume` | continue from `runs/<trial>/weights/last.pt` |
| `--eval_only` | re-export and evaluate the existing `best.pt` without training |
| `--out_root` / `--runs` | write results/checkpoints and the Ultralytics runs elsewhere (e.g. Google Drive) |
| `--time_hours` | stop cleanly after a training-time budget |
| `--batch` / `--workers` | override the config values |

Add Graph-W with `python src/segmentation/prepare_data.py --src <Graph-F> --graph_w <Graph-W root> --out data/graphf_seg`.

**Inference on new boards** (the instructor's hidden or sample data):

```bash
bash scripts/run_segmentation.sh --data /path/to/boards --input_scale 1.0     # full-resolution boards; add masks/ for metrics
```

`inference_segmentation.py` imports only external packages. It rebuilds the network from the plain checkpoint
(architecture YAML + state_dict, with its own HighResProto384 definition), so it runs without `src/`.

## Outputs and assignment checklist

| Required | Where |
|---|---|
| Training/evaluation source | `src/segmentation/` |
| Translucent predicted instance masks (assignment palette) | `results/segmentation/<board>_pred.png` (prediction next to ground truth) |
| AP/mAP/PR/F1 plots, losses, class-wise AP/F1 | `results/segmentation/*_threshold_and_pr_curves.png`, `*_classwise_ap_f1.png`, `*_training_curves.png`, `trial_comparison.png` |
| JSON statistics (same keys across trials) | `results/segmentation/segmentation_stats.json`: `config_name, seed, epochs, total_params, trainable_params, train_loss, val_loss, val_metrics, test_metrics, threshold, data_ratio, runtime, checkpoint_name` (plus extras) |
| Best checkpoint | `checkpoints/best_segment.ckpt` |
| Standalone inference | `scripts/run_segmentation.sh` → `src/segmentation/inference_segmentation.py` |

`train_loss` and `val_loss` are the summed Ultralytics loss terms (box + seg + cls + dfl) at the best epoch. The
individual terms are in `loss_terms_at_best_epoch`.

## Verification done (CPU, Python 3.11, torch 2.14, ultralytics 8.4.180)

- **Data preparation:** ran on the full Graph-F data (162 boards in 25 s, no unknown mask colours). Tile labels were
  checked visually against the boards.
- **Metric code:** checked against hand-computed cases (perfect predictions give 1.0; duplicate, misclassification and
  half-overlap cases match the expected COCO 101-point values).
- **Checkpoint rebuild:** the network rebuilt from the plain checkpoint produces **bit-identical** outputs to the
  Ultralytics `best.pt`, and its prototypes are at stride 2 for trial 3.
- **Decoder:** checked against Ultralytics' own predictor using pretrained COCO weights. Detections are the same, with
  mask IoU 0.95–0.99.
- **Tile merging:** unit-tested on a seam-cut large part (restored), a duplicate (dropped) and seam-touching
  neighbours (kept separate).
- **Graph-W path:** tested with the `ACM-109_Bottom` sample copied as several boards. All 57 component boxes become
  separate instances (touching resistors included), and labels map as in Exercise 1.
- **Crash test:** a run was killed after epoch 1; `--resume` continued at epoch 2, then `--eval_only` and the report
  worked, with everything written to a stand-in Drive folder. The notebook's state detection (done, new,
  trained-but-unevaluated) was also checked.
- **Smoke runs (trials 1 and 3):** training ran end to end, followed by export, t\* selection, test evaluation,
  overlays, JSON, `report.py` and `run_segmentation.sh`. The HighResProto384 refine weights moved away from their zero
  initialisation, confirming they are in the optimizer.

## Known limitations

- **Merged instances:** touching same-class parts merge into one instance in both the labels and the evaluation
  (inherent to class-only masks).
- **Very large parts:** parts longer than about 2× the tile overlap at 0.5× scale (e.g. some QA and P parts) are
  rebuilt by seam merging, but their masks can be less accurate near seams.
- **One seed per trial:** report mean ± std only if more seeds are run.

## Changes from the reference notebooks

- **Class IDs:** `fpic(1)` assigned class IDs by colour frequency, which gives arbitrary IDs that don't match the
  taxonomy. The FPIC palette is now mapped explicitly.
- **Validation split:** the notebooks carved validation out per image, leaking crops of the same PCB into validation.
  The split is now grouped by PCB.
- **Resolution:** whole-board 768 px training (trial 1) is kept as the baseline, and trials 2–3 add tiling.
- **Trial 2:** there was no trial 2 notebook (`results/segmentation/segmentation_stats.json` expected one). It is now a real trial.
- **Consistent evaluation:** a single board-level evaluator, with t\* chosen on validation and frozen for test, is used
  for all trials. The notebooks mixed tile/val/test definitions and NMS settings.

## Citations

- GraphPCB dataset: Lan Tian (Iris), https://www.kaggle.com/datasets/irislan/graphpcb (MIT); https://github.com/BlueSkyLT/GraphPCB
- FPIC-component: https://datasetninja.com/fpic-component; colour palette from PCBSegClassNet `create_mask.py`
  (https://github.com/CandleLabAI/PCBSegClassNet)
- Ultralytics YOLOv8 (AGPL-3.0), https://github.com/ultralytics/ultralytics; pretrained `yolov8n-seg.pt` (COCO)
- Split folder: https://www.kaggle.com/code/aadiparakh/graphpcb
