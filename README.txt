M-Octave: Efficient Frequency-Aware Transfer Learning for CT-Based Lung Cancer Subtype Classification
=====================================================================================================

Description
-----------

The project investigates four-class CT image classification using pretrained convolutional networks and frequency-aware feature continuations. M-Octave processes high- and low-resolution feature streams, recalibrates the high-resolution channels with Efficient Channel Attention (ECA), exchanges information between the resolutions, and reconstructs the features with a residual connection.

This package is a reconstruction of the method described in the manuscript, not a copy of the original experimental source code. It provides training, evaluation, dataset screening, ablation, cross-validation, computational profiling, and pathway visualization scripts. Before it is deposited as the study's reproducibility code, compare the implementation choices and generated results with the original source, logs, checkpoints, and split files. No original trained weights, predictions, or experimental outputs are supplied in this archive.

Dataset information
-------------------

- Dataset: Chest CT-Scan Images (Mohamed Hany, 2020), publicly distributed on Kaggle: https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images
- Task: image-level, four-class classification of 2D CT images.
- Partitions: the dataset provider's predefined training, validation, and test directories. The manuscript reports 1,000 images.

| Category | Train | Validation | Test | Total |
| Adenocarcinoma | 195 | 23 | 120 | 338 |
| Large Cell Carcinoma | 115 | 21 | 51 | 187 |
| Normal | 148 | 13 | 54 | 215 |
| Squamous Cell Carcinoma | 155 | 15 | 90 | 260 |
| Total | 613 | 72 | 315 | 1,000 |

All images are mapped to the four classes above using the source directory labels. Patient identifiers are not available in the distributed dataset, so this is an image-level experiment; duplicate screening does not establish patient independence. The dataset is not bundled. Obtain it from the provider and follow the provider's access and redistribution terms.

Download the dataset using the link above, extract its archive, and identify the directory containing the three splits. Preserve the source class directories and file names. The expected layout is:

    data/
      train/
        adenocarcinoma_.../
        large.cell.carcinoma_.../
        normal/
        squamous.cell.carcinoma_.../
      valid/
        adenocarcinoma_.../
        large.cell.carcinoma_.../
        normal/
        squamous.cell.carcinoma_.../
      test/
        adenocarcinoma/
        large.cell.carcinoma/
        normal/
        squamous.cell.carcinoma/

The names may contain the original anatomical and staging suffixes. The script also accepts val or validation instead of valid. Label indices are 0: Adenocarcinoma, 1: Large Cell Carcinoma, 2: Normal, and 3: Squamous Cell Carcinoma. Original experiment class index order must be verified before loading any external checkpoint.

Code information
----------------

| File | Purpose |
| prepare_data.py | Build image inventory, screen exact and near-duplicate pairs, flag cross-partition matches |
| data.py | Preprocessing, augmentation, dataset and data loaders |
| model.py | M-Octave, conventional Octave, Plain continuation, pretrained backbones and full EfficientNet-B0 |
| train.py | End-to-end training, validation, best-checkpoint selection |
| evaluate.py | Original and overlap-filtered test evaluation using the same checkpoint |
| metrics.py | Metrics, confusion matrices and per-image probability exports |
| experiments.py | Graft placement, architecture searches, final comparison, ablation and backbone studies |
| cross_validate.py | Paired five-fold training and evaluation; nominal paired statistics |
| profile_model.py | Parameter counts and convolution/linear FLOP estimates |
| gradcam.py | Pathway-specific Grad-CAM visualization |
| requirements.txt | Python dependencies |
| tests/ | Synthetic-data and model smoke tests |

Requirements
------------

The manuscript reports Python 3.12, PyTorch 2.13.0, torchvision 0.28.0, CUDA build 13.0, an NVIDIA RTX 4060 (8 GB VRAM), an Intel Core i9, 32 GB RAM, FP32 and disabled cuDNN benchmarking. The exact PyTorch, torchvision and CUDA combination is taken from the manuscript and was not independently verified in this environment. Confirm it against the original training machine; use a compatible torch/torchvision wheel pair and GPU driver. Other packages are specified as compatible ranges because their original versions were not reported.

From the extracted project directory:

    python -m venv .venv

Activate the environment:
- Windows PowerShell: .venv\Scripts\Activate.ps1
- Linux/macOS: source .venv/bin/activate

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip freeze > installed_requirements.txt

If the reported torch/torchvision pins cannot be installed, verify the actual original environment rather than substituting versions without recording the change. For a CUDA-specific installation, use the appropriate official PyTorch installation command for the verified pair and then install the remaining dependencies. Training uses a GPU when available and falls back to CPU otherwise. Pretrained initialization requires the corresponding ImageNet-1K weights to be available in the torchvision cache (downloaded by torchvision on first use, if internet access permits). No medical-image data are uploaded by the scripts.

Usage instructions
------------------

Run all commands from this directory. The examples use data as the dataset root; replace it with the actual extracted path. The scripts use artifacts/data/manifest.csv by default. Use fresh output directories for training.

1. Prepare and screen data

    python prepare_data.py --data data --output artifacts/data

Outputs: manifest.csv, pairs.csv, split_counts.csv, pair_counts.csv, and audit_summary.json. Compare the actual counts with the manuscript before training. The audit does not remove or modify original images.

The manuscript reports 47 flagged test images and a filtered test subset of 268 images; check whether this reconstruction yields the same path-level exclusions. The exact original hash/resize implementation and flagged image list should accompany the submission.

2. Train the selected M-Octave configuration

    python train.py --data data --output runs/m_octave --graft 6 --variant m_octave --alpha 0.125 --rc 384 --kernel 3

Training saves best.pt, history.csv, settings.json, development_split.csv and validation predictions/metrics. The best checkpoint is selected by validation macro-F1 (the earliest checkpoint wins a tie). All retained backbone layers are fine-tuned.

3. Evaluate the checkpoint

    python evaluate.py --data data --checkpoint runs/m_octave/best.pt --output results/m_octave

The script evaluates the original test split once, then subsets its predictions using the cross-partition flags. It saves the original and filtered predictions, metrics, and confusion matrices separately. The training and validation sets remain unchanged.

4. Run matched variants and architectural experiments

    python experiments.py --mode final --data data --output runs/final
    python experiments.py --mode graft --data data --output runs/graft
    python experiments.py --mode joint --data data --output runs/joint
    python experiments.py --mode single --data data --output runs/single --kernels 3 5 7
    python experiments.py --mode backbones --data data --output runs/backbones --seeds 42 43 44

The final experiment uses the selected M-Octave allocation (0.125) and reference allocation (0.5) for conventional Octave. Graft and hyperparameter experiments are validation-only. The joint search covers ratios 0.125, 0.25 and 0.5 with internal widths 128, 256, 384 and 512; the reference kernel is 3. The single-factor kernel grid and three-run seeds above are provisional because the exact original settings were not stated. Replace them with the original values.

5. Component ablations

    python experiments.py --mode ablation --data data --output runs/ablation --seeds 42 43 44

This separately removes ECA, the second Octave operation, and residual fusion. It also runs the full configuration using the same seeds for comparison. Report results and variation across runs; the original count and seeds of the ablation repetitions must be confirmed.

6. Paired five-fold cross-validation

    python cross_validate.py --data data --output runs/cv

By default, cross-validation uses the source development set (train + validation), stratified into five held-out folds. A separate stratified inner validation split (10% of each development fold) is used for checkpoint selection. Plain and M-Octave share identical train/inner-validation/held-out partitions and training seeds. The source test partition is excluded by default.

This is an explicit reconstructed protocol, not a verified copy of the original fold assignments. To reproduce the original protocol, supply the exact original fold/role file:

    python cross_validate.py --data data --output runs/cv_original --fold-file original_folds.csv

The CSV format is path,fold,role. Each fold (1 through 5) includes every image in the selected pool exactly once, with roles train, valid, or held_out. Each image must be held out once across the five folds. If the actual experiment included all three source partitions, use --pool all explicitly and disclose that protocol. Preserve the generated fold_assignments.csv, fold_scores.csv, paired_statistics.json, and per-fold predictions. Results describe variability across dependent image-level folds, not independent patient cohorts. The t-based confidence intervals and tests are nominal.

7. Computational profiling and pathway Grad-CAM

    python profile_model.py --variant full --output results/full_profile.json
    python profile_model.py --variant octave --alpha 0.5 --output results/octave_profile.json
    python profile_model.py --variant m_octave --alpha 0.125 --output results/m_octave_profile.json
    python gradcam.py --checkpoint runs/m_octave/best.pt --image "data/test/adenocarcinoma/example.png" --output results/gradcam

Replace example.png with an existing image. Profiling reports exact parameter counts and estimates convolution/linear FLOPs as two operations per multiply-accumulate. Other operations are excluded, and the manuscript does not identify its profiler or counting convention. The reported model sizes and FLOPs must be verified with the original code and profiler. The Grad-CAM script uses the predicted class unless --class-index is supplied; attribution maps are descriptive rather than causal clinical evidence.

8. Smoke tests

    python -m unittest discover -s tests -v

The data audit and metric tests use only generated inputs. Model tests run with randomly initialized weights and no dataset or weight download. Smoke tests do not establish reproduction of manuscript results.

Methodology
-----------

Data preparation and integrity

Training: RGB conversion, random resized crop to 224 × 224, random horizontal flipping (0.5), brightness and contrast jitter (0.5 each), salt-and-pepper noise (0.001), and ImageNet normalization. There is no rotation. Validation and testing: RGB conversion, resize to 256 (shorter edge), center crop to 224, and ImageNet normalization.

All unordered image pairs are screened using file SHA-256 and decoded RGB pixel SHA-256 (including dimensions). For non-exact pairs, the 64-bit pHash and dHash distance thresholds are 12 and 10, respectively (logical OR). Grayscale images are resized to 128 × 128 and SSIM is evaluated; candidates at or above 0.95 are strong near-duplicates. The implementation uses Lanczos resizing, conventional DCT-based pHash, adjacent-pixel dHash, and SSIM with a uniform 7 × 7 window and sample covariance. These implementation details and RGB conversion for pixel hashing are reconstruction choices pending confirmation. Exact, pixel-only, strong near-duplicate, and other hash candidates are mutually exclusive. Cross-partition exact/pixel/strong-near matches flag both images; only flagged test images are excluded in the complementary evaluation.

Network architecture

The EfficientNet-B0 prefix retains the stem and MBConv stages through the selected complete boundary: stage 3 (g4, 40 × 28 × 28), stage 4 (g5, 80 × 14 × 14), or stage 5 (g6, 112 × 14 × 14). Two continuation blocks yield 192 and 320 channels, followed by a pointwise projection to 1280 channels, batch normalization, SiLU, global average pooling, dropout 0.4 and a four-class linear layer.

M-Octave first creates high- and low-resolution features from the input tensor; ECA (kernel 3) selectively modulates the high-resolution branch. A second Octave operation performs within-resolution depthwise separable 3 × 3 convolutions and bidirectional cross-resolution 1 × 1 projections. The low-resolution stream is upsampled by nearest neighbor, concatenated, and projected to the output width. A learned 1 × 1 shortcut with batch normalization is used where channels differ; otherwise the shortcut is the identity.

The manuscript leaves several details open. The implementation provisionally sets each Octave internal width equal to rc, rounds the low-frequency channel count, uses 2 × 2 stride-two average pooling (floor on odd dimensions), and places average-pooling spatial transitions of strides 1 and 2 before the respective blocks. Adjust the two transition strides using --transitions after consulting the original source. The Plain and conventional Octave controls use reconstructed baseline definitions (see model.py), and alternative backbones use their last stride-16 feature interface. These choices are not verified against the original model code.

Optimization and evaluation

| Setting | Value |
| Optimizer | Adam |
| Loss | Multiclass cross-entropy |
| Initial/minimum learning rate | 0.001 / 0.000001 |
| Scheduler | Cosine annealing, T_max = 30 |
| Batch size | 32 |
| Epochs | 30 |
| Weight decay | 0 |
| Label smoothing | None |
| Base seed | 42 |
| Checkpoint selection | Validation macro-F1 |
| Precision | FP32 |

Metrics are stored as fractions (multiply by 100 for percentages). Macro precision, recall, and F1 average all four labels with equal weight. Accuracy, per-class metrics, error counts, and confusion matrices are also saved. The original benchmark is the 315-image test set; complementary filtering uses the same trained checkpoints and deterministic input transformations.

Seed setting and deterministic cuDNN options improve reproducibility, but exact numerical equality depends on the actual software, hardware, original configuration, and data. No independent clinical validity or patient-level generalization is implied.

Citations
---------

1. Hany, M. (2020). Chest CT-Scan Images. Kaggle. https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images
2. Chen, Y., et al. (2019). Drop an Octave: Reducing Spatial Redundancy in Convolutional Neural Networks with Octave Convolution. ICCV.
3. Wang, Q., et al. (2020). ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks. CVPR.
4. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.
5. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV.
6. Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. ICLR.

Cite the M-Octave manuscript when using the verified implementation. Add the final published bibliographic citation or DOI when available.
