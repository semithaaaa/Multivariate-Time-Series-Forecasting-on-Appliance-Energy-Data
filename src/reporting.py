from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def save_eda_plots(df: pd.DataFrame, fig_dir: Path) -> Dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)

    out = {}

    plt.figure(figsize=(14, 4))
    plt.plot(df["date"], df["Appliances"], linewidth=1.0)
    plt.title("Appliances Energy Consumption Over Time")
    plt.xlabel("Date")
    plt.ylabel("Appliances (Wh)")
    plt.tight_layout()
    p = fig_dir / "eda_appliances_timeseries.png"
    plt.savefig(p, dpi=160)
    plt.close()
    out["timeseries"] = str(p)

    corr_cols = [
        "Appliances",
        "lights",
        "T1",
        "RH_1",
        "T2",
        "RH_2",
        "T_out",
        "RH_out",
        "Windspeed",
        "Press_mm_hg",
    ]
    corr = df[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    p = fig_dir / "eda_correlation_heatmap.png"
    plt.savefig(p, dpi=160)
    plt.close()
    out["heatmap"] = str(p)

    plt.figure(figsize=(12, 5))
    sns.boxplot(data=df[["Appliances", "lights", "T_out", "RH_out"]])
    plt.title("Boxplot for Key Variables")
    plt.tight_layout()
    p = fig_dir / "eda_boxplot_key_vars.png"
    plt.savefig(p, dpi=160)
    plt.close()
    out["boxplot"] = str(p)

    return out


def save_prediction_plot(
    y_true,
    y_pred,
    title: str,
    output_path: Path,
    max_points: int = 1200,
) -> None:
    plt.figure(figsize=(14, 5))
    if len(y_true) > max_points:
        y_true = y_true[-max_points:]
        y_pred = y_pred[-max_points:]

    plt.plot(y_true, label="Actual", linewidth=1.2)
    plt.plot(y_pred, label="Predicted", linewidth=1.2)
    plt.title(title)
    plt.xlabel("Time index")
    plt.ylabel("Appliances (Wh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_residual_plot(y_true, y_pred, output_path: Path) -> None:
    residuals = y_true - y_pred
    plt.figure(figsize=(12, 4))
    plt.plot(residuals, linewidth=1.0)
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Residuals (Actual - Predicted)")
    plt.xlabel("Time index")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_training_history_plot(train_loss, val_loss, output_path: Path, title: str) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(train_loss, label="Train Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_metrics_table(metrics_map: Dict[str, Dict[str, float]], output_path: Path) -> None:
    rows = []
    for model_name, metrics in metrics_map.items():
        row = {"Model": model_name}
        row.update(metrics)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("RMSE")
    df.to_csv(output_path, index=False)


def write_report_markdown(
    output_path: Path,
    metadata: Dict,
    selected_features: List[str],
    top_importances: List[Tuple[str, float]],
    metrics_before_opt: Dict[str, Dict[str, float]],
    metrics_after_opt: Dict[str, float],
) -> None:
    lines: List[str] = []

    lines.append("# Assessment Report: Multivariate Time-Series Prediction Using Deep Learning")
    lines.append("")
    lines.append("**Candidate:** Nethum Perera")
    lines.append(f"**Date:** {metadata['run_date']}")
    lines.append("")
    lines.append("## Table of Contents")
    lines.append("1. Introduction")
    lines.append("2. Data Insights")
    lines.append("3. Preprocessing")
    lines.append("4. Feature Engineering")
    lines.append("5. Model Design")
    lines.append("6. Results")
    lines.append("7. Model Optimization")
    lines.append("8. Challenges and Solutions")
    lines.append("9. Conclusion")
    lines.append("10. References")
    lines.append("")

    lines.append("## 1. Introduction")
    lines.append(
        "This project predicts appliance energy consumption (`Appliances`) from multivariate environmental and temporal inputs sampled every 10 minutes. "
        "The workflow follows a strict chronological split, builds baseline machine learning models, and compares them with recurrent deep learning models (LSTM/GRU), "
        "followed by hyperparameter optimization."
    )
    lines.append("")

    lines.append("## 2. Data Insights")
    lines.append(f"- Total records used after feature engineering: {metadata['records_after_feature_engineering']}")
    lines.append(f"- Train/Test split: {metadata['train_records']} / {metadata['test_records']}")
    lines.append(f"- Date range: {metadata['date_min']} to {metadata['date_max']}")
    lines.append("- EDA plots generated:")
    lines.append("  - reports/figures/eda_appliances_timeseries.png")
    lines.append("  - reports/figures/eda_correlation_heatmap.png")
    lines.append("  - reports/figures/eda_boxplot_key_vars.png")
    lines.append("")

    lines.append("## 3. Preprocessing")
    lines.append(f"- Missing value strategy: {metadata['missing_strategy']}")
    lines.append(
        f"- Missing values: before={metadata['missing_before']}, after={metadata['missing_after']}"
    )
    lines.append(f"- Outlier treatment: {metadata['outlier_strategy']}")
    lines.append(f"- Numeric columns processed: {metadata['outlier_columns_capped']}")
    lines.append(f"- Scaling method: {metadata.get('best_scaler', 'Optimal Scaler')} for features and target (fit on train set only)")
    lines.append("")

    lines.append("## 4. Feature Engineering")
    lines.append("Engineered feature groups:")
    lines.append("- Time-based features: hour, month, weekend indicator, cyclical encodings")
    lines.append("- Rolling statistics: 1-hour and 3-hour moving mean/std of `Appliances`")
    lines.append("- Lag features: 1, 3, 6, 12, and 18 steps (10-minute resolution)")
    lines.append("- Interaction features: indoor/outdoor temperature-humidity interactions")
    lines.append(f"- Selected top features (Random Forest importance, top-{len(selected_features)}):")
    for feat in selected_features:
        lines.append(f"  - {feat}")

    lines.append("")
    lines.append("Top feature importances:")
    for name, imp in top_importances:
        lines.append(f"- {name}: {imp:.4f}")
    lines.append("")

    lines.append("## 5. Model Design")
    lines.append("Baseline models:")
    lines.append("- Linear Regression")
    lines.append("- Random Forest Regressor")
    lines.append("- Extra Trees Regressor")
    lines.append("- HistGradientBoosting Regressor")
    lines.append("")
    lines.append("Deep learning models (PyTorch):")
    lines.append("- LSTM Regressor")
    lines.append("- GRU Regressor")
    lines.append("- Input: sequences of engineered/scaled features")
    lines.append("- Loss: MSE")
    lines.append("- Optimizers explored: Adam, AdamW, RMSprop")
    lines.append("- Regularization: dropout + early stopping")
    lines.append("")

    lines.append("## 6. Results")
    lines.append("Performance before optimization:")
    for model_name, m in metrics_before_opt.items():
        lines.append(
            f"- {model_name}: MAE={m['MAE']:.4f}, RMSE={m['RMSE']:.4f}, "
            f"MAPE={m['MAPE']:.2f}%, R2={m['R2']:.4f}"
        )
    lines.append("")
    lines.append("Generated result plots:")
    lines.append("- reports/figures/pred_vs_actual_best_model.png")
    lines.append("- reports/figures/residuals_best_model.png")
    lines.append("- reports/figures/training_history_best_model.png (Used to detect underfitting/overfitting over epochs)")
    lines.append("- reports/model_metrics.csv")
    lines.append("")

    best_pre_name, best_pre_metrics = min(
        metrics_before_opt.items(), key=lambda kv: kv[1]["RMSE"]
    )

    lines.append("## 7. Model Optimization")
    tuning_method = metadata.get("tuning_method", "Optuna")
    optuna_trials = metadata.get("optuna_trials", "N/A")
    lines.append(
        f"{tuning_method} was used for hyperparameter optimization with {optuna_trials} trials over sequence length, hidden units, layers, dropout, learning rate, batch size, optimizer, weight decay, epoch budget, and early stopping patience."
    )
    if "optuna_search_space" in metadata:
        lines.append("Search space used:")
        for k, v in metadata["optuna_search_space"].items():
            lines.append(f"- {k}: {v}")
    lines.append(
        f"- Best model before optimization: {best_pre_name} (RMSE={best_pre_metrics['RMSE']:.4f})"
    )
    lines.append("Best optimized deep model performance:")
    lines.append(
        f"- Optimized model: MAE={metrics_after_opt['MAE']:.4f}, RMSE={metrics_after_opt['RMSE']:.4f}, "
        f"MAPE={metrics_after_opt['MAPE']:.2f}%, R2={metrics_after_opt['R2']:.4f}"
    )
    rmse_delta = metrics_after_opt["RMSE"] - best_pre_metrics["RMSE"]
    lines.append(f"- RMSE change vs best pre-optimization model: {rmse_delta:+.4f}")
    lines.append("")

    lines.append("## 8. Challenges and Solutions")
    lines.append("- Challenge: Temporal leakage risk in preprocessing and split.")
    lines.append("  - Solution: All transformations were fit on train first; chronological split maintained.")
    lines.append("- Challenge: Spiky target values and outliers.")
    lines.append("  - Solution: Data was smoothed using Exponential Moving Average (EMA) to preserve trends, and robust multi-scaler pipelines were tested.")
    lines.append("- Challenge: Model overfitting in recurrent networks.")
    lines.append("  - Solution: Dropout and early stopping with validation monitoring.")
    lines.append("")

    lines.append("## 9. Conclusion")
    if best_pre_name in {"LSTM", "GRU"}:
        lines.append(
            "The final pipeline combines robust preprocessing, informative temporal feature engineering, baseline benchmarking, "
            "and tuned recurrent deep learning models. In this run, a deep model achieved the lowest error, "
            "indicating that sequence modeling captured additional temporal structure beyond classical baselines."
        )
    else:
        lines.append(
            "The final pipeline combines robust preprocessing, informative temporal feature engineering, baseline benchmarking, "
            "and tuned recurrent deep learning models. In this run, a tree/linear baseline achieved the lowest error, "
            "while deep models provided a strong comparative workflow but did not exceed the best baseline metric."
        )
    lines.append("")

    lines.append("## 10. References")
    lines.append("1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.")
    lines.append("2. Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. arXiv:1406.1078.")
    lines.append("3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.")
    lines.append("4. Chollet, F. (2021). Deep Learning with Python (2nd ed.). Manning.")
    lines.append("5. Hyndman, R., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.).")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_run_summary(output_path: Path, payload: Dict) -> None:
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
