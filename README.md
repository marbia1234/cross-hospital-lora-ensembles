# When Does Self-Training Help Across Hospitals?

**Uncertainty-guided LoRA ensembles on pathology and ImageNet backbones**

Marbia Sohail · Mubashra Bibi
CS-878 Deep Learning, Fall 2026 · School of Electrical Engineering and Computer Science (SEECS), NUST, Islamabad

📄 Paper: [`paper/CS878_Research_Paper_.pdf`](paper/CS878_Research_Paper_.pdf)

---

## Overview

A tumour classifier trained on slides from one hospital often fails at another hospital, because the stain colour changes. Self-training on unlabelled patches from the new hospital is a common fix, but it can also teach the model its own mistakes.

We study **uncertainty-guided self-training with an ensemble of five Low-Rank Adaptation (LoRA) members** that share one frozen Vision Transformer. Only the patches that the ensemble is sure about become pseudo-labels. We run the same method on two backbones with the **same ViT-B/16 design and size**:

- **Phikon**, pre-trained on pathology tiles;
- an **ImageNet-21k ViT-B**, pre-trained on ordinary photos.

We train on hospital 3 of Camelyon17-WILDS, adapt on five unlabelled slides of hospital 2, and test on five other held-out slides, with three seeds.

![Pipeline](figures/pipeline.png)

## Main results

| | Phikon | ImageNet ViT-B |
|---|---|---|
| Self-training runs that improve (3 seeds × 4 methods) | **12 of 12** | 3 of 12 |
| Best held-out accuracy (stain-diverse + normalization + self-training) | **97.10 ± 0.16%** | 92.72 → 91.97% |
| Tumour patches wrongly pseudo-labelled "normal" in the last round (B4, seed 0) | **63** | 1,964 |

- **The backbone decides.** On Phikon, self-training helps in every run. On the ImageNet ViT-B it is unreliable, and calibration becomes worse in all 12 runs.
- **Why:** the ImageNet model is *confidently* wrong on darker tumours, and all members share these errors, so no uncertainty filter can remove them. A colour intervention shows that the stain is the cause, and class-balance shift is not.
- **Stain-view score (ours):** predict each patch in 6 colour versions; if the answer depends on the colour, do not trust it. It finds wrong predictions better than confidence, entropy or mutual information (AUROC 0.851 vs 0.802).
- **Our fix on the failing case:** choosing pseudo-labels with the stain-view score on the ImageNet ViT-B (hospital 2, seed 0) cuts the tumours taught as "normal" from 1,964 to 1,076 and halves the accuracy drop (−4.24 → −2.09 points). It is a partial fix; the pathology-backbone pipeline is the full fix.
- **Second dataset (PatchCamelyon, 10,000 test patches, no PCam label used for training):** 82.7% without adaptation → **88.7%** after self-training with stain-view pseudo-label selection (entropy selection: 87.1%), AUROC **96.8%**.

![Three-seed gains](figures/three_seed_gains.png)

All result tables are in [`results/`](results).

## Data

- **Camelyon17-WILDS** ([Koh et al., 2021](https://proceedings.mlr.press/v139/koh21a.html)): 96 × 96 H&E patches of lymph-node tissue from five hospitals. One fixed split (data seed 0) is used for every experiment:

  | Split | Hospital | Patches | Labels used for training? |
  |---|---|---|---|
  | Train (source) | 3 | ≈ 10,000 | yes |
  | Validation | 0 + 4 | ≈ 2,700 | only to choose the round |
  | Adapt (target) | 2, five slides | 20,000 | **never** |
  | Test (held out) | 2, five other slides | 20,000 | only to score |

- **PatchCamelyon** ([Veeling et al., 2018](https://arxiv.org/abs/1806.03962)), from the Hugging Face dataset `1aurent/PatchCamelyon`: 20,000 patches of the official validation split as unlabelled adapt data, 10,000 patches of the official test split for scoring.

The image data are not stored in this repository; the notebooks download them. The exact Camelyon17-WILDS split used in every experiment is in [`data_splits/`](data_splits): one CSV per split with the WILDS patch index, hospital, slide and label, so the same patches can be selected again. The PatchCamelyon patches are drawn with fixed random seeds in notebook 13.

## Notebooks

The notebooks were run on Kaggle (free T4 GPUs) in this order, about 70 GPU-hours in total. Each notebook's first cell says which earlier outputs it needs as Kaggle inputs; the dataset `cs878-data` is the saved output of notebook 01. All notebooks check whether a file already exists before downloading or computing it, so an interrupted run can be resumed by attaching its own output.

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_data_and_source_training` | Prepares the splits, trains the source LoRA members on hospital 3, measures the gap |
| 02 | `02_self_training_imagenet_vitb` | Six self-training methods on the ImageNet ViT-B (seed 0) |
| 03 | `03_error_analysis` | Which patches self-training fixes and breaks |
| 04 | `04_stain_normalization_test` | Colour intervention: recolouring hospital 2 to hospital 3 |
| 05 | `05_self_training_with_stain_fixes` | Self-training with normalization and darker augmentation |
| 06 | `06_stain_view_score_and_phikon_members` | Stain-view score; Phikon source members |
| 07 | `07_self_training_phikon_seeds_0_1` | Self-training on Phikon, seeds 0 and 1 |
| 08 | `08_self_training_phikon_seed_2` | Self-training on Phikon, seed 2 |
| 09 | `09_self_training_imagenet_vitb_seeds` | Self-training on the ImageNet ViT-B, seeds 1 and 2 |
| 10 | `10_phikon_b2_and_mutual_information` | B2 (single models) and mutual information on Phikon |
| 11 | `11_figures_and_checks` | Exact pseudo-label counts, real patches, slide map |
| 12 | `12_demo_and_referral` | Prediction with a "refer to a pathologist" flag |
| 13 | `13_patchcamelyon_adaptation` | PatchCamelyon: test-time augmentation and entropy-based self-training |
| 14 | `14_patchcamelyon_stain_view_selection` | PatchCamelyon: self-training with stain-view pseudo-label selection |
| 15 | `15_patchcamelyon_prior_check` | PatchCamelyon: AUROC and prior correction (CPU only) |
| 16 | `16_imagenet_stain_view_selection` | ImageNet ViT-B, hospital 2: self-training with stain-view pseudo-label selection |

## Reproducing the results

1. Run notebook 01 (Colab or Kaggle). It downloads Camelyon17-WILDS, builds the split in `data_splits/` and trains the source members. Save its `cs878_project/` folder as a Kaggle dataset named `cs878-data`.
2. Run notebooks 02 to 16 in order on Kaggle with a GPU (T4 or P100) and Internet on. Each notebook lists the earlier outputs it needs as inputs in its first cell.
3. The tables and figures are written to `cs878_project/results/` of each run; the numbers reported in the paper are collected in [`results/`](results).

## Setup

```bash
pip install -r requirements.txt
```

The main settings are: frozen ViT-B/16 backbone, LoRA rank 8 on the attention query and value projections (294,912 trainable weights per member), five members, 3 source epochs (batch 64, AdamW), and five self-training rounds keeping 30% → 90% of the patches per predicted class, 200 steps per round with half source and half pseudo-labelled batches.

## Citation

If you use this code, please cite (see also [`CITATION.cff`](CITATION.cff)):

```
M. Sohail and M. Bibi, "When Does Self-Training Help Across Hospitals? Uncertainty-Guided
LoRA Ensembles on Pathology and ImageNet Backbones," CS-878 Deep Learning project report,
SEECS, NUST, 2026.
```

## License

Code: MIT License (see [`LICENSE`](LICENSE)). The datasets and pre-trained backbones keep their own licenses.
