# NESS-Net reproduction on Kaggle

This repository documents a two-stage training run for [Zheng et al., 2026](https://doi.org/10.1109/TCSVT.2026.3673067). Both NESS-Net stages were trained on Kaggle using the [authors’ code](https://github.com/EricLie-c/NESS-Net/tree/7b3d6316fab568637315751ce406c41d6b75e93a) and a Microsoft ImageNet-22K Swin-B backbone. No trained NESS-Net weights from the authors were used.

[Research report](NESS_Net_Reproduction_Final_Report.pdf) · [All benchmark scores and differences](NESS_comparison.csv)

## Results

Nine benchmarks, 4,444 test images. Each dataset contributes equally to the averages. The reference is the refinement row in Table I.

| Metric | Paper | Reproduction |
|---|---:|---:|
| S ↑ | 0.8710 | 0.8728 |
| Adaptive F ↑ | 0.8734 | 0.8704 |
| Adaptive E ↑ | 0.9154 | 0.9135 |
| MAE ↓ | 0.0457 | 0.0469 |

DES had the largest discrepancy. The evaluator counts RGBD135 once for DES. The refinement batch size was 2 versus 8 in the paper. This comparison covers one run.

## Running the notebooks

Open the folder in VS Code or import individual notebooks into Kaggle. Use two T4 GPUs and enable internet. Obtain the training and test archives through the upstream project. Checkpoint paths in continuation notebooks refer to private Kaggle runs. Replace them with your own mounted paths and check the expected starting epoch before running.

1. Start with [general training](kaggle_general_training.ipynb) on 2,185 examples. Use the general continuation notebooks to reach epoch 35 with batch size 8.
2. Attach NESS_general_35.pth to [refinement](kaggle_refinement_epoch_01.ipynb). Continue to epoch 30 with batch size 2. The [last run](kaggle_refinement_30.ipynb) resumes from completed epoch 29.
3. Attach NESS_refinement_30.pth and the test archive to [evaluation](kaggle_evaluation.ipynb). The [evaluation script](evaluate_ness.py) checks prediction filenames before computing metrics.

The remaining notebooks preserve session-specific retries and recovery options. Do not run every file in alphabetical order. Datasets, weights and the upstream checkout are excluded. ChatGPT and Codex assisted with notebook adaptation, Kaggle execution, verification and reporting.
