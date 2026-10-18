Run A - Graph-W only (96 px crops, 3 trials, seed 0, epochs cap 40, patience 6).
Train = official Graph-W train (validation = 15% of its boards), test = official Graph-W test (10 boards).
Files: `classification_stats.json` (3 trials), `<trial>_plots.png`, `<board>_pred.png` (boxes coloured by predicted class).
The checkpoints are not in git (see Drive backup). Uploaded unlabelled by the team; labelled here after checking the JSON
(img_size 96, test scores 0.474 / 0.455 / 0.487 match the Cell 6 output of that run).
