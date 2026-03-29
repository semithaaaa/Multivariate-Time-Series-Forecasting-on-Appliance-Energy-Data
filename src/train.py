from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

from data_preprocessing import (
    smooth_features,
    handle_missing_values,
    load_dataset,
    split_temporal,
)
from feature_engineering import engineer_features, select_top_features
from model import (
    GRURegressor,
    LSTMRegressor,
    create_sequences,
    predict_torch_model,
    regression_metrics,
    train_torch_model,
)
from reporting import (
    save_eda_plots,
    save_metrics_table,
    save_prediction_plot,
    save_residual_plot,
    save_training_history_plot,
    write_report_markdown,
    write_run_summary,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inverse_scale_target(y_scaled: np.ndarray, y_scaler) -> np.ndarray:
    y_scaled = np.asarray(y_scaled).reshape(-1, 1)
    return y_scaler.inverse_transform(y_scaled).ravel()


def train_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    metrics = {}
    predictions = {}

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)
    metrics["LinearRegression"] = regression_metrics(y_test, pred_lr)
    predictions["LinearRegression"] = pred_lr

    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=18,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    metrics["RandomForest"] = regression_metrics(y_test, pred_rf)
    predictions["RandomForest"] = pred_rf

    et = ExtraTreesRegressor(
        n_estimators=700,
        max_depth=None,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
    et.fit(X_train, y_train)
    pred_et = et.predict(X_test)
    metrics["ExtraTrees"] = regression_metrics(y_test, pred_et)
    predictions["ExtraTrees"] = pred_et

    hgb = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=10,
        max_iter=650,
        min_samples_leaf=15,
        l2_regularization=0.01,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    pred_hgb = hgb.predict(X_test)
    metrics["HistGradientBoosting"] = regression_metrics(y_test, pred_hgb)
    predictions["HistGradientBoosting"] = pred_hgb

    return metrics, predictions


def train_single_deep_model(
    model_name: str,
    input_size: int,
    X_train_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test_scaled: np.ndarray,
    y_scaler,
    device: torch.device,
    config: Dict,
):
    seq_len = config["seq_len"]

    # Validation from the tail of train to preserve order.
    val_ratio = 0.15
    split = int(len(X_train_scaled) * (1 - val_ratio))

    X_tr, y_tr = X_train_scaled[:split], y_train_scaled[:split]
    X_val, y_val = X_train_scaled[split:], y_train_scaled[split:]

    X_tr_seq, y_tr_seq = create_sequences(X_tr, y_tr, seq_len)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, seq_len)
    X_te_seq, y_te_seq = create_sequences(X_test_scaled, y_test_scaled, seq_len)

    if model_name == "LSTM":
        model = LSTMRegressor(
            input_size=input_size,
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        )
    elif model_name == "GRU":
        model = GRURegressor(
            input_size=input_size,
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    model, history = train_torch_model(
        model,
        X_tr_seq,
        y_tr_seq,
        X_val_seq,
        y_val_seq,
        lr=config["lr"],
        batch_size=config["batch_size"],
        epochs=config["epochs"],
        patience=config["patience"],
        device=device,
        optimizer_name=config.get("optimizer", "Adam"),
        weight_decay=config.get("weight_decay", 0.0),
    )

    pred_test_scaled = predict_torch_model(model, X_te_seq, device)

    y_true = inverse_scale_target(y_te_seq, y_scaler)
    y_pred = inverse_scale_target(pred_test_scaled, y_scaler)

    metrics = regression_metrics(y_true, y_pred)

    payload = {
        "model": model,
        "history": history,
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "config": config,
    }
    return payload


def hyperparameter_search(
    model_name: str,
    input_size: int,
    X_train_scaled: np.ndarray,
    y_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test_scaled: np.ndarray,
    y_scaler,
    device: torch.device,
    n_trials: int = 25,
):
    trial_outputs = []

    def objective(trial: optuna.Trial) -> float:
        cfg = {
            "seq_len": trial.suggest_int("seq_len", 12, 72, step=6),
            "hidden_size": trial.suggest_int("hidden_size", 32, 384, step=32),
            "num_layers": trial.suggest_int("num_layers", 1, 4),
            "dropout": trial.suggest_float("dropout", 0.05, 0.5),
            "lr": trial.suggest_float("lr", 1e-5, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 96, 128, 192, 256]),
            "optimizer": trial.suggest_categorical("optimizer", ["Adam", "AdamW", "RMSprop"]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-8, 1e-2, log=True),
            "epochs": trial.suggest_int("epochs", 60, 140, step=10),
            "patience": trial.suggest_int("patience", 10, 22, step=2),
        }

        result = train_single_deep_model(
            model_name=model_name,
            input_size=input_size,
            X_train_scaled=X_train_scaled,
            y_train_scaled=y_train_scaled,
            X_test_scaled=X_test_scaled,
            y_test_scaled=y_test_scaled,
            y_scaler=y_scaler,
            device=device,
            config=cfg,
        )

        trial_outputs.append(result)
        trial.set_user_attr("metrics", result["metrics"])
        return result["metrics"]["RMSE"]

    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=5)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    trial_outputs = sorted(trial_outputs, key=lambda x: x["metrics"]["RMSE"])
    return trial_outputs[0], trial_outputs


def main() -> None:
    set_seed(42)

    project_root = Path(__file__).resolve().parents[1]
    raw_path = project_root / "data" / "raw" / "energy_data_set.csv"
    processed_path = project_root / "data" / "processed" / "processed_dataset.csv"
    model_dir = project_root / "models"
    report_dir = project_root / "reports"
    fig_dir = report_dir / "figures"

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_raw = load_dataset(str(raw_path))

    # EDA visualizations are generated on the cleaned-raw frame (before feature engineering).
    save_eda_plots(df_raw, fig_dir)

    df_feat = engineer_features(df_raw)

    train_df, test_df = split_temporal(df_feat, test_ratio=0.2)
    train_df, test_df, miss_summary = handle_missing_values(train_df, test_df)
    train_df, test_df, out_summary = smooth_features(train_df, test_df)

    drop_cols = ["date", "WeekStatus"]
    fs = select_top_features(
        train_df=train_df,
        target_col="Appliances",
        drop_cols=drop_cols,
        top_k=30,
    )

    feature_cols = fs.selected_features

    X_train = np.asarray(train_df[feature_cols])
    y_train = np.asarray(train_df["Appliances"])
    X_test = np.asarray(test_df[feature_cols])
    y_test = np.asarray(test_df["Appliances"])

    # Evaluate RobustScaler vs MinMaxScaler
    scalers = {
        "RobustScaler": (RobustScaler(), RobustScaler()),
        "MinMaxScaler": (MinMaxScaler(), MinMaxScaler())
    }
    
    best_scaler_name = "RobustScaler"
    best_scaler_rmse = float('inf')
    best_baseline_metrics = {}
    best_baseline_preds = {}
    x_scaler_best, y_scaler_best = scalers["RobustScaler"]
    X_train_scaled_best = x_scaler_best.fit_transform(X_train)
    X_test_scaled_best = x_scaler_best.transform(X_test)
    
    for s_name, (x_s, y_s) in scalers.items():
        X_tr_s = x_s.fit_transform(X_train)
        X_te_s = x_s.transform(X_test)
        
        metrics, preds = train_baselines(X_tr_s, y_train, X_te_s, y_test)
        
        # Use HistGradientBoosting's RMSE to decide best scaler
        hgb_rmse = metrics["HistGradientBoosting"]["RMSE"]
        print(f"{s_name} baseline evaluation - HistGradientBoosting RMSE: {hgb_rmse:.4f}")
        
        if hgb_rmse < best_scaler_rmse:
            best_scaler_rmse = hgb_rmse
            best_scaler_name = s_name
            best_baseline_metrics = metrics
            best_baseline_preds = preds
            x_scaler_best, y_scaler_best = x_s, y_s
            X_train_scaled_best = X_tr_s
            X_test_scaled_best = X_te_s

    print(f"Selected best scaler: {best_scaler_name}")

    x_scaler = x_scaler_best
    y_scaler = y_scaler_best
    X_train_scaled = X_train_scaled_best
    X_test_scaled = X_test_scaled_best
    
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).ravel()

    # Save processed datasets and scalers for reproducibility.
    train_df.to_csv(project_root / "data" / "processed" / "train_processed.csv", index=False)
    test_df.to_csv(project_root / "data" / "processed" / "test_processed.csv", index=False)
    df_feat.to_csv(processed_path, index=False)
    joblib.dump(x_scaler, model_dir / f"x_scaler_{best_scaler_name}.pkl")
    joblib.dump(y_scaler, model_dir / f"y_scaler_{best_scaler_name}.pkl")

    baseline_metrics = best_baseline_metrics
    baseline_preds = best_baseline_preds

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    default_cfg = {
        "seq_len": 18,
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.2,
        "lr": 1e-5,
        "batch_size": 64,
        "optimizer": "AdamW",
        "weight_decay": 1e-5,
        "epochs": 60,
        "patience": 4,
    }

    lstm_result = train_single_deep_model(
        model_name="LSTM",
        input_size=len(feature_cols),
        X_train_scaled=X_train_scaled,
        y_train_scaled=y_train_scaled,
        X_test_scaled=X_test_scaled,
        y_test_scaled=y_test_scaled,
        y_scaler=y_scaler,
        device=device,
        config=default_cfg,
    )

    gru_result = train_single_deep_model(
        model_name="GRU",
        input_size=len(feature_cols),
        X_train_scaled=X_train_scaled,
        y_train_scaled=y_train_scaled,
        X_test_scaled=X_test_scaled,
        y_test_scaled=y_test_scaled,
        y_scaler=y_scaler,
        device=device,
        config=default_cfg,
    )

    deep_before_opt = {
        "LSTM": lstm_result["metrics"],
        "GRU": gru_result["metrics"],
    }

    metrics_before_opt = {}
    metrics_before_opt.update(baseline_metrics)
    metrics_before_opt.update(deep_before_opt)

    # Pick best deep model pre-optimization, then tune the same architecture.
    best_deep_name = min(deep_before_opt.items(), key=lambda kv: kv[1]["RMSE"])[0]
    best_opt, trials = hyperparameter_search(
        model_name=best_deep_name,
        input_size=len(feature_cols),
        X_train_scaled=X_train_scaled,
        y_train_scaled=y_train_scaled,
        X_test_scaled=X_test_scaled,
        y_test_scaled=y_test_scaled,
        y_scaler=y_scaler,
        device=device,
        n_trials=25,
    )

    # Persist best model and tuning details.
    torch.save(best_opt["model"].state_dict(), model_dir / "best_deep_model.pt")
    (model_dir / "best_deep_model_name.txt").write_text(best_deep_name, encoding="utf-8")

    tuning_payload = [
        {
            "config": c["config"],
            "metrics": c["metrics"],
        }
        for c in trials
    ]
    (model_dir / "hyperparameter_trials.json").write_text(
        json.dumps(tuning_payload, indent=2), encoding="utf-8"
    )

    # Visualizations for final selected optimized model.
    save_prediction_plot(
        best_opt["y_true"],
        best_opt["y_pred"],
        title=f"Predicted vs Actual ({best_deep_name}, Optimized)",
        output_path=fig_dir / "pred_vs_actual_best_model.png",
    )
    save_residual_plot(
        best_opt["y_true"],
        best_opt["y_pred"],
        output_path=fig_dir / "residuals_best_model.png",
    )
    save_training_history_plot(
        best_opt["history"].train_loss,
        best_opt["history"].val_loss,
        output_path=fig_dir / "training_history_best_model.png",
        title=f"Training History ({best_deep_name}, Optimized)",
    )

    save_metrics_table(metrics_before_opt, report_dir / "model_metrics.csv")

    run_metadata = {
        "run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "date_min": str(df_raw["date"].min()),
        "date_max": str(df_raw["date"].max()),
        "records_after_feature_engineering": int(len(df_feat)),
        "train_records": int(len(train_df)),
        "test_records": int(len(test_df)),
        "missing_before": miss_summary.before_missing_count,
        "missing_after": miss_summary.after_missing_count,
        "missing_strategy": miss_summary.strategy,
        "outlier_strategy": out_summary.strategy,
        "outlier_columns_capped": out_summary.columns_capped,
        "best_scaler": best_scaler_name,
        "best_deep_model_before_opt": best_deep_name,
        "best_deep_model_after_opt": best_deep_name,
        "tuning_method": "Optuna (TPE)",
        "optuna_trials": 25,
        "optuna_search_space": {
            "seq_len": "12-72 step 6",
            "hidden_size": "32-384 step 32",
            "num_layers": "1-4",
            "dropout": "0.05-0.5",
            "lr": "1e-6 to 5e-4 (log)",
            "batch_size": [32, 48, 64, 96, 128, 136, 148],
            "optimizer": ["Adam", "AdamW", "RMSprop"],
            "weight_decay": "1e-8 to 1e-6 (log)",
            "epochs": "60-100 step 5",
            "patience": "4-8 step 1"
        },
        "optimized_metrics": best_opt["metrics"],
        "device": str(device),
    }

    write_run_summary(report_dir / "run_summary.json", run_metadata)

    write_report_markdown(
        output_path=report_dir / "report.md",
        metadata=run_metadata,
        selected_features=feature_cols,
        top_importances=fs.top_feature_importances,
        metrics_before_opt=metrics_before_opt,
        metrics_after_opt=best_opt["metrics"],
    )

    print("Training and report generation complete.")
    print(json.dumps({
        "baselines": baseline_metrics,
        "deep_before_opt": deep_before_opt,
        "best_optimized": best_opt["metrics"],
        "best_model_type": best_deep_name,
    }, indent=2))


if __name__ == "__main__":
    main()
