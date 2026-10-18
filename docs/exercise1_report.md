# Exercise 1 - PCB component classification: methods, experiments and results

Status: **draft; run D (W+F with strong aug) and the smoke test are open.** Numbers marked `[fill from ...]` were not captured in the notes this report was
written from. Fill them from the `classification_stats.json` of the named run (do not estimate them).

## 1. Task and metric

Classify each annotated component box of a PCB into the 25 canonical classes.
`S_cls = 0.20 P_macro + 0.20 R_macro + 0.60 F1_macro` (macro over the classes present in the evaluated set).
Final utility is `S_cls * E * A` (efficiency E from the trainable-parameter count, A = data-ratio penalty).

## 2. Data

| Set | Train boards / boxes | Test boards / boxes | Source |
|---|---|---|---|
| Graph-W | 37 / 4,973 | 10 / 2,004 | WACV 2019 PCB boards with VOC boxes (supplied by the group) |
| Graph-F | 115 / 22,647 | 47 / 3,818 | official GraphPCB Graph-F split (images + class masks) |

Counts are after label mapping (void and unmapped boxes removed).
No external images were added, so the data ratio is `r = 1.0` (`A = 1`). The only external resource is the ImageNet
pretrained weights of torchvision models (IMAGENET1K_V1).

**Graph-W.** Boxes come from the supplied XML files. Source labels are `<type> <designator>`. Box coordinates are never
modified; the context padding is applied only when cutting the crop (see 3).

**Graph-F.** The dataset has no XML. The masks use the *original FPIC palette* of PCBSegClassNet
(`create_mask.py`); we checked all 25 RGB values against that file. Pipeline (built with the team's other worker):
1. `scripts/fetch_graphf.py` downloads the official 115/47 split (images, masks, split manifest) from the public
   output of the Kaggle notebook `aadiparakh/graphpcb`, which materialises the `irislan/graphpcb` data (MIT licence).
   A Kaggle dataset copy was used on Kaggle runs.
2. `scripts/graphf_masks_to_voc.py` maps each mask colour to a class and turns every 8-connected region of one colour into
   one VOC box (`<component NAME>`); colours outside the palette are void.
3. `docs/graphf_size_report.md` lists region sizes per class.

Known limitation: masks carry no instance ids, so touching same-class parts merge into one box and a part partly painted
over by a later polygon can split. The Exercise 2 notes report that same-class parts rarely touch on these boards;
we did not measure the merge rate. Graph-F boxes are therefore weaker labels than the Graph-W XML boxes.

The validation split is carved out of the official train split **by physical PCB** (Graph-F files `*_cc_N` are crops of
one board and stay together), 15%, seed 0. The official test splits are never used for training, selection or the
threshold.

Train class counts (Graph-W / Graph-F): R 1480/9113, C 1972/7802, U 208/788, Q 45/768, J 399/632, L 64/637, RA 0/433,
D 71/421, RN 53/339, TP 195/272, IC 51/271, P 96/250, CR 4/224, M 4/14, BTN 44/72, FB 17/101, CRA 0/54, SW 71/49,
T 1/49, F 9/56, V 0/41, LED 114/44, S 2/36, QA 0/37, JP 73/144.

## 3. Label mapping (also in `data_mapping.json`)

- Graph-W: the alphabetic prefix of the designator is matched to a class code (longest code first, so `TP1` is TP,
  not T). If no code matches, the type word is used (e.g. `capacitor unknown` is C, `resistor network RM1` is RN).
- Void types: `text`, `component text`, `pads`, `pins`.
- Everything else is **ignored** in training and in testing (e.g. `emi filter`, `clock`, `zener diode`,
  `electrolytic capacitor`, `heatsink`, `display`, `unknown`; a few hundred boxes in Graph-W). We did not guess classes
  for them. The full list with counts is printed at the start of every training run.
- Graph-F: colour to class as described above.

## 4. Model and training

- **Input:** context crop of each box (10% padding, clamped to the board), padded to a square (aspect preserved), resized
  to 96 px (Graph-W-only run) or 128 px (later runs).
- **Trials** (all fully fine-tuned, so trainable = total parameters; all start from ImageNet weights):

| Trial | Architecture / source | Total = trainable params | LR | Class sampling |
|---|---|---:|---|---|
| resnet18_sqrtbal | torchvision ResNet-18 | 11,189,337 | 1e-3 | sampling weight ~ 1/sqrt(class freq) |
| mnv3small_sqrtbal | torchvision MobileNetV3-Small | 1,543,481 | 2e-3 | 1/sqrt(freq) |
| effb0_fullbal | torchvision EfficientNet-B0 | 4,039,573 | 1e-3 | 1/freq (full balance) |

- **Optimisation:** AdamW (weight decay 1e-4), OneCycleLR, mixed precision, batch 64, label smoothing 0.1, cross-entropy.
- **Imbalance:** `WeightedRandomSampler` (power 0.5 or 1.0 as above).
- **Augmentation:** rot90, horizontal and vertical flips (boards have arbitrary orientation), colour jitter (base). Option
  `strong` adds random-resized-crop scale/aspect jitter and stronger colour jitter.
- **Early stopping / checkpointing:** validation macro F1, patience 6 (configurable); the best checkpoint is written to disk
  (fsync) on every improvement, then reloaded for evaluation.
- **Threshold:** `t*` is the value in [0,1] (step 0.01) maximising validation `S_cls`, frozen before the test sets are
  evaluated. A prediction below `t*` is rejected (miss for recall, not a prediction for precision).
- **Selection:** the best trial of a run is chosen by validation `S_cls`.
- Seeds: 0 for all runs reported here (single seed, so no mean +- std yet).

## 5. Experiments

| Run | Data | Crop | Epochs cap / patience | Output |
|---|---|---|---|---|
| A | Graph-W only | 96 | 40 / 6 | `[Drive folder, W-only backup]` |
| B | Graph-W + Graph-F | 128 | 40 / 6 | `[Drive folder <OUT_DIR_WF>]` |
| C | Graph-F only, `--aug strong` (ablation, Kaggle, ResNet-18 only) | 128 | 20 / 20 | `results/classification/runC_f_only/` |

Commands: `src/classification/train_classification.py --train_root <roots> --test_root <roots> --epochs E --patience P --img_size S [--aug strong] [--only <trial>]`
(see `notebooks/exercise1_kaggle.ipynb`).

## 6. Results

### Run A - Graph-W only (test = Graph-W test, 10 boards)

| Trial | Epochs run | t* | P_macro | R_macro | F1_macro | Val S_cls | **Test S_cls** |
|---|---:|---:|---:|---:|---:|---:|---:|
| resnet18_sqrtbal | 10 | 0.00 | 0.537 | 0.457 | 0.459 | 0.710 | 0.474 |
| mnv3small_sqrtbal | 24 | 0.00 | 0.466 | 0.461 | 0.449 | 0.680 | 0.455 |
| effb0_fullbal | 13 | 0.18 | 0.503 | 0.502 | 0.476 | 0.789 | **0.487** |

Best by validation: effb0_fullbal. Its Graph-W test per-class F1: R 0.93, C 0.92, TP 0.74, J 0.70, RN 0.70, P 0.68, U 0.66,
LED 0.50, L 0.43, BTN 0.40, SW 0.36, FB 0.33, D 0.31, Q 0.29, JP 0.25, IC 0.24, T 0.12, F 0.00 (18 of 25 classes occur in the test set).

### Run B - Graph-W + Graph-F (test = both sets)

| Trial | Epochs run | Val S_cls | Test S_cls combined | Graph-W test | Graph-F test |
|---|---:|---:|---:|---:|---:|
| resnet18_sqrtbal | 25 (best epoch 18) | 0.379 (best of run by val) | 0.414 | 0.486 | 0.326 |
| mnv3small_sqrtbal | 11 | 0.327 | 0.394 | 0.463 | 0.340 |
| effb0_fullbal | 13 | 0.374 | 0.397 | 0.478 | 0.349 |

Validation sets differ between runs A and B (A: 6 Graph-W boards; B: 27 boards, mostly Graph-F, all 25 classes), so
validation scores are **not comparable across runs**; only test scores on the same test set are.

ResNet-18 per-class F1 (run B). Graph-F test: R 0.93, C 0.94, U 0.74, Q 0.72, FB 0.80, RN 0.61, L 0.40, J 0.39, D 0.35,
T 0.29, CR 0.13, P 0.07, and 0.00 for M (n=65), IC (29), F (13), RA (5), S (3), SW (2), TP (1), LED (1).
Graph-W test: R 0.96, C 0.94, P 0.84, BTN 0.80, J 0.79, RN 0.65, U 0.61, SW 0.51, D 0.45, JP 0.40, Q 0.38, TP 0.36, L 0.29,
LED 0.29, IC 0.15, and 0.00 for FB, T, F.

### Run C - Graph-F only ablation
ResNet-18 only, strong augmentation, 20 epochs (no early stop), trained on Graph-F train only (validation: 7 Graph-F boards,
so not comparable to A/B). Val S_cls 0.384, t* = 0.37. Graph-F test: S_cls **0.320** (P 0.329, R 0.336, F1 0.311, accuracy 0.877).
Graph-W was not used, so it was not scored on Graph-W test. For reference, the W+F ResNet-18 (run B) scores 0.326 on the
same Graph-F test: dropping Graph-W and adding strong augmentation did not improve Graph-F test performance (single seed,
and two changes at once, so neither effect is isolated).

### Plots and overlays
`results/classification/`: per-trial `<trial>_plots.png` (macro P(t), R(t), F1(t) on test, train/val loss and val accuracy,
confusion matrix) and `<board>_pred.png` (boxes coloured by predicted class with the assignment palette).
Per-run copies are in `results/classification/run*/`; `results/classification/classification_stats.json` merges all runs (`run` field, `config_name` prefixed with the run). Run C's overlays (26-57 MB each) are not in the repo.

## 7. Analysis (observations and hypotheses)

- **Observed:** R and C (about 75-80% of all boxes) reach F1 of about 0.93; macro scores are low because many classes score near 0.
- **Observed:** adding Graph-F did not change the Graph-W test score (0.46-0.48 in both runs). We cannot say whether it
  helped Graph-F, because no Graph-W-only model was scored on the Graph-F test.
- **Observed:** classes with many training boxes but few training boards fail on new boards (RA: 433 boxes on 10 boards, F1 0
  on its single test board; M: 18 train boxes, 65 test boxes on other boards).
- **Observed:** in run B early stopping ended MobileNet and EfficientNet at epochs 10-12 of 40 and ResNet-18 at epoch 24 (best epoch 18), all while the OneCycle learning rate was still well above its final value; validation F1 stayed between 0.29 and 0.36 for every trial.
- **Hypotheses (untested):** cross-board generalisation is the limit (few boards per class); object scale varies strongly
  between boards and 128 px loses detail on large parts; strong scale augmentation or a relative-size input may help.
  Strong augmentation was only run together with the Graph-F-only change (run C), where it gave no gain on Graph-F test (0.320 vs 0.326); a W+F run with `--aug strong` has not been run (TODO).
- **Label noise:** Graph-F boxes come from masks (merged regions); Graph-W has ambiguous U vs IC and SW vs S designators.

## 8. Integrity notes

- Train/test overlap is asserted in code; the test set is evaluated only after `t*` is frozen.
- Model selection inside a run uses validation only. We did look at test per-class scores and test class counts (and a size
  report that includes test boards) to diagnose failures and to plan later experiments, so later runs were *motivated* by
  test observations although their selection is by validation. Report this when describing run D.
- Single seed; no confidence intervals. With 1-3 test boxes for several classes, per-class F1 is very noisy.

## 9. Reproduction

1. `conda env create -f config.yml && conda activate csf425`
2. Graph-F: `python scripts/fetch_graphf.py --out graphf_raw && python scripts/graphf_masks_to_voc.py --root graphf_raw/Graph-F_split --out graphf_voc`
3. Train: `python src/classification/train_classification.py --train_root <graph_w>/train graphf_voc/train --test_root <graph_w>/test graphf_voc/test --out_dir results/classification --ckpt_dir checkpoints --epochs 40 --patience 6 --img_size 128`
4. Inference: `scripts/run_classification.sh <graph_w>/test graphf_voc/test` (reads `checkpoints/best_classification.ckpt`).

## 10. Still to do before submission

- Final checkpoint: run B ResNet-18 (val S_cls 0.379, best of the three trials sharing one validation set; 11,189,337 parameters, all trainable), t* = 0.48, not stored in the file, so `run_classification.sh` passes it.
- Environment: Kaggle log shows Tesla T4, torch 2.11.0+cu128, Python 3.13; Colab (runs A, B): T4, Python 3.13.15, torch 2.11.0+cu130, torchvision 0.26.0+cu130 (read on a Colab T4 runtime after training; the training logs did not record versions).
- Run `scripts/run_classification.sh` once in a clean environment (not yet run).
- Merge with the Exercise 2 folder into the required `CSF425_2026_XX/` layout and write the top-level README.
