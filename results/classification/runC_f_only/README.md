# Run C: Graph-F only, strong augmentation (ResNet-18)

- Train data: Graph-F official train only (115 boards, 22,647 boxes; 15% of boards held out for validation, seed 0).
- Evaluated on the Graph-F official test split only (47 boards, 3,818 boxes). Graph-W was not used or evaluated.
- Config: ResNet-18 (torchvision ImageNet), 128 px, `--aug strong`, 20 epochs, patience 20 (early stopping effectively off), lr 1e-3, sampler power 0.5, seed 0.
- Result: val S_cls 0.384 (7 Graph-F validation boards; not comparable to Run A/B validation sets), t* = 0.37, Graph-F test S_cls 0.320 (P 0.329, R 0.336, F1 0.311).
- Hardware/software (from the Kaggle log): Tesla T4, torch 2.11.0+cu128, Python 3.13.
- Only the ResNet-18 trial was run, so this is a single-trial ablation. Checkpoints and the six 26-57 MB overlays were left out of git.
- Source: public Kaggle notebook output (run name `run3_strongaug`).
