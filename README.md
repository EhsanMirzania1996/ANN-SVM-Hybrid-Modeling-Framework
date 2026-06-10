# ANN-SVM Hybrid Modeling Framework

This project is a professional, self-contained machine learning framework for regression modeling on the provided Excel dataset. It hybridizes an Artificial Neural Network (ANN) with a Support Vector Machine (SVM) by using the ANN as a nonlinear feature extractor and the SVM as the final regression model.

The default modeling assumption is that `Evaporation_mm` is the response variable, because it is the most natural continuous target in the supplied dataset. You can change the target column from the command line if you want to model another numeric variable.

## Project Highlights

- Loads the provided Excel dataset directly from the `data/` folder.
- Uses chronological train/test splitting, which is appropriate for time-ordered monthly observations.
- Builds a hybrid ANN-SVM regression workflow with clean preprocessing and feature scaling.
- Reports complete `Train` and `Test` outputs for the hybrid model and compares them against standalone ANN and standalone SVM baselines.
- Saves prediction files, evaluation summaries, feature lists, plots, and a JSON experiment summary for GitHub-ready reporting.

## Project Structure

```text
ann_svm_hybrid_framework/
|-- data/
|   `-- Dataset.xlsx
|-- outputs/
|-- src/
|   `-- ann_svm_hybrid/
|       |-- __init__.py
|       |-- config.py
|       |-- data.py
|       |-- features.py
|       |-- metrics.py
|       |-- model.py
|       `-- pipeline.py
|-- run_model.py
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Evaluation Criteria

The framework calculates and prints the following evaluation criteria for both the training and testing partitions:

- `MAE`
- `RMSE`
- `R2`
- `MAPE (%)`
- `sMAPE (%)`
- `Bias`

## Example Default Results

With the default settings and the supplied dataset, the hybrid model produced the following results on June 9, 2026:

| Partition | MAE | RMSE | R2 | MAPE (%) | sMAPE (%) | Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3.577752 | 4.518766 | 0.987234 | 14.027014 | 12.769042 | 0.123943 |
| Test | 5.459384 | 6.805575 | 0.975516 | 22.780743 | 14.808052 | 0.925962 |

## Output Files

After execution, the framework writes the following artifacts into `outputs/`:

- `train_predictions.csv`
- `test_predictions.csv`
- `all_predictions.csv`
- `hybrid_metrics_summary.csv`
- `hybrid_metrics_summary.txt`
- `model_comparison.csv`
- `model_comparison.txt`
- `feature_columns.csv`
- `ann_training_loss.csv`
- `ann_loss_curve.png`
- `hybrid_predictions_over_time.png`
- `hybrid_parity_plot.png`
- `model_rmse_comparison.png`
- `experiment_summary.json`

## How to Run This Framework

1. Open a terminal inside the `ann_svm_hybrid_framework` folder.
2. Install the required packages:

```bash
python -m pip install -r requirements.txt
```

3. Run the framework with the default target variable `Evaporation_mm`:

```bash
python run_model.py
```

4. If you want to model another numeric column, pass it with `--target`:

```bash
python run_model.py --target Rainfall_mm
```

5. If you want to change the main experiment settings, use command-line options such as:

```bash
python run_model.py --epochs 2000 --lag-steps 5 --hidden-layers 96,48 --svr-c 15 --svr-epsilon 0.04
```

When the run finishes, the framework prints the full training and testing evaluation results in the terminal and saves all output files in the `outputs/` folder.
