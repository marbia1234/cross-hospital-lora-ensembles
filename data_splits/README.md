# Data splits (Camelyon17-WILDS, data seed 0)

| File | Contents | Used for |
|---|---|---|
| `source_train_meta.csv` | WILDS train split, hospitals 0, 3 and 4 | only the **hospital-3** rows are used, for training the LoRA members |
| `source_val_meta.csv` | WILDS in-distribution validation, hospitals 0, 3 and 4 | only the **hospital 0 and 4** rows are used, to choose the self-training round |
| `ood_val_meta.csv` | WILDS validation hospital 1 | not used in the hospital-3 setting |
| `target_adapt_meta.csv` | hospital 2, five adaptation slides | unlabelled self-training data (labels never used for training) |
| `target_test_meta.csv` | hospital 2, five other held-out slides | final evaluation only |

Columns: `wilds_idx` (index in the WILDS Camelyon17 v1.0 metadata), `hospital`, `slide`, `y` (1 = tumour in the central 32 × 32 region).
The adaptation and test slides are disjoint.
