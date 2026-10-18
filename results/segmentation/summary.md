# Exercise 2 results

S_seg = 0.20 AP50 + 0.50 mAP50:95 + 0.30 F1_mask (board-level, masks at 0.5x board resolution; t* chosen on validation boards and frozen for test).

| Trial | Trainable params | Epochs (best) | t* | Val S_seg | Test AP50 | Test mAP50:95 | Test F1 | Test S_seg | Test S_seg Graph-F | Test S_seg Graph-W (box masks) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| trial1_whole_baseline | 3,396,587 | 68 (48) | 0.06 | 0.1469 | 0.0614 | 0.0380 | 0.0822 | 0.0559 | 0.0402 | 0.0983 |
| trial2_tiled **(best)** | 3,396,587 | 65 (45) | 0.31 | 0.3378 | 0.1806 | 0.1184 | 0.1894 | 0.1521 | 0.1609 | 0.2270 |

Trials included in the selection: trial1_whole_baseline, trial2_tiled. Without results (not included, not estimated): trial3_tiled_hires, trial4_tiled_hires_v8s.
Best trial (by validation S_seg): **trial2_tiled** -> `checkpoints/best_segment.ckpt`.
