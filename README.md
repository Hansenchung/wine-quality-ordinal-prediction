# Wine Quality Prediction & Production QC

End-to-end machine learning pipeline for predicting wine quality ratings and tuning pre-bottling reject/blend thresholds from physicochemical lab measurements (UCI *Vinho Verde* red & white datasets).

## Key Features
- **Flexible Data Ingestion:** Loads local CSVs (`winequality-red.csv`, `winequality-white.csv`) with automatic fallback to the UCI repository URL and optional duplicate removal.
- **Domain Feature Engineering:** Computes free-to-total $\text{SO}_2$ ratio, bound $\text{SO}_2$, total acidity, and alcohol-to-density interaction features.
- **Ordinal & Nominal Modeling:** Benchmarks Frank & Hall cumulative-link ordinal logistic regression against multinomial Logistic Regression and Random Forest using 5-fold stratified CV, Quadratic Weighted Kappa (QWK), MAE, and macro-F1.
- **Explainability & QC Thresholding:** Generates permutation importance charts, SHAP summary plots, and precision-recall curves tuned to catch low-quality batches at a target recall.