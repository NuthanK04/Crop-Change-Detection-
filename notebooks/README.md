# Notebooks

| # | Notebook | Purpose |
|---|----------|---------|
| 01 | `01_data_exploration.ipynb` | Load raw data, visualize NDVI distributions |
| 02 | `02_preprocessing.ipynb` | Normalize, compute NDVI features, save to `data/processed/` |
| 03 | `03_model_training.ipynb` | Train stacking ensemble (RF + XGB + LGB → LR) |
| 04 | `04_evaluation.ipynb` | RMSE, R², F1-score, confusion matrix, change maps |

Run notebooks in order. Ensure `data/processed/` contains your feature CSV before starting notebook 03.
