# Model Artifact Bundle Manifest

All files below are produced by the training pipeline (`src/*.py`) and are
the ONLY files `predict.py` depends on at inference time. None should ever
be hand-edited.

| File | Produced by | Purpose |
|---|---|---|
| `preprocessing_pipeline.joblib` | `preprocess_pipeline.py` (Phase 7) | Fitted sklearn `Pipeline` (imputer + scaler + one-hot encoder). Fit ONCE on train data only. |
| `feature_names.joblib` | `preprocess_pipeline.py` (Phase 7) | Ordered list of feature names AFTER preprocessing/encoding - needed to interpret SHAP values correctly. |
| `raw_feature_columns.joblib` | `preprocess_pipeline.py` (Phase 7) | Ordered list of feature names BEFORE preprocessing - the exact column order `predict.py` must hand to the pipeline. |
| `all_fitted_models.joblib` | `train.py` (Phase 8) | Dict of all 6 baseline models, fit on full train set. Kept for comparison/audit, not used in production scoring. |
| `best_xgboost.joblib` | `tune.py` (Phase 9) | Tuned XGBoost model (2-stage RandomizedSearchCV -> GridSearchCV). |
| `best_random_forest.joblib` | `tune.py` (Phase 9) | Tuned RandomForest model. |
| `final_model.joblib` | `evaluate.py` (Phase 10) | **The production model.** Whichever tuned model won on the out-of-time test set (currently RandomForest_Tuned). This is what `predict.py` and the Streamlit app load. |

## Retraining checklist

When retraining on new data, regenerate ALL files above in order
(Phase 7 -> 8 -> 9 -> 10) and never mix artifacts from different training
runs - the preprocessing pipeline and the model must always come from the
same run, since feature order and scaling statistics are tightly coupled
to how the model was trained.
