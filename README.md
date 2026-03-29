# Appliance Energy Prediction Assessment

## Project Structure

- data/raw: Original dataset
- data/processed: Processed train/test datasets and engineered dataset
- notebooks: Optional notebook workspace
- src: Modular source code
- models: Saved model weights, scalers, and tuning logs
- reports: Final report, metrics, and figures

## Environment

- Python 3.9+
- PyTorch-based deep learning implementation (LSTM and GRU)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the project root:

```bash
cd src
python train.py
```

This will:

1. Load and preprocess the dataset.
2. Engineer and select features.
3. Train baseline models (Linear Regression, Random Forest, ExtraTrees, HistGradientBoosting).
4. Train deep models (LSTM, GRU).
5. Perform hyperparameter optimization for the best deep model family using Optuna (TPE sampler).
   - Default setup runs 25 trials with expanded ranges: sequence length 12-72, hidden units 32-384, learning rate 1e-5 to 5e-3 (log), batch size 16-256, optimizers (Adam/AdamW/RMSprop), weight decay, and larger epoch budgets with early stopping.
6. Save artifacts under models and reports.
   - Training learning curves to analyze model overfitting/underfitting are saved in `reports/figures/training_history_best_model.png`

## Outputs

- reports/report.md: Full assessment write-up with required sections
- reports/run_summary.json: Run metadata and optimized metrics
- reports/model_metrics.csv: Model comparison metrics
- reports/figures/*.png: EDA and performance plots
- models/best_deep_model.pt: Best optimized deep model weights
- models/hyperparameter_trials.json: Hyperparameter tuning results

## Notes

- Temporal split is used to avoid data leakage.
- Missing values are handled using linear interpolation + train-median validation.
- Outliers are smoothed via Exponential Moving Average (EMA) to preserve trends without disruptive drops.
- A dynamic scaler selection automatically picks between `RobustScaler` and `MinMaxScaler` using baseline validation RMSE logic ensuring the cleanest mapping fit.
- Deep learning performance incorporates full overfit/underfit analysis via generated Learning Curves.
