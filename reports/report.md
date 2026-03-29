# Assessment Report: Multivariate Time-Series Prediction Using Deep Learning

**Candidate:** Nethum Perera
**Date:** 2026-03-29 13:36:42

## Table of Contents
1. Introduction
2. Data Insights
3. Preprocessing
4. Feature Engineering
5. Model Design
6. Results
7. Model Optimization
8. Challenges and Solutions
9. Conclusion
10. References

## 1. Introduction
This project predicts appliance energy consumption (`Appliances`) from multivariate environmental and temporal inputs sampled every 10 minutes. The workflow follows a strict chronological split, builds baseline machine learning models, and compares them with recurrent deep learning models (LSTM/GRU), followed by hyperparameter optimization.

## 2. Data Insights
- Total records used after feature engineering: 19717
- Train/Test split: 15773 / 3944
- Date range: 2016-01-11 17:00:00 to 2016-05-27 18:00:00
- EDA plots generated:
  - reports/figures/eda_appliances_timeseries.png
  - reports/figures/eda_correlation_heatmap.png
  - reports/figures/eda_boxplot_key_vars.png

## 3. Preprocessing
- Missing value strategy: Linear interpolation + train-median imputation
- Missing values: before=0, after=0
- Outlier treatment: Exponential Moving Average (span=5) smoothing for outliers
- Numeric columns processed: 55
- Scaling method: MinMaxScaler for features and target (fit on train set only)

## 4. Feature Engineering
Engineered feature groups:
- Time-based features: hour, month, weekend indicator, cyclical encodings
- Rolling statistics: 1-hour and 3-hour moving mean/std of `Appliances`
- Lag features: 1, 3, 6, 12, and 18 steps (10-minute resolution)
- Interaction features: indoor/outdoor temperature-humidity interactions
- Selected top features (Random Forest importance, top-30):
  - Appliances_lag_1
  - Appliances_lag_3
  - Appliances_rolling_mean_1h
  - Appliances_rolling_std_1h
  - Appliances_rolling_std_3h
  - Appliances_lag_6
  - hour_sin
  - Appliances_lag_18
  - Visibility
  - lights
  - Appliances_lag_12
  - Appliances_rolling_mean_3h
  - Windspeed
  - hour_cos
  - T4
  - Press_mm_hg
  - T8
  - RH_2
  - T2
  - T9
  - delta_RH1_RHout
  - RH_9
  - rv2
  - rv1
  - T3
  - T1
  - RH_5
  - T7
  - delta_T1_Tout
  - RH_out

Top feature importances:
- Appliances_lag_1: 0.9165
- Appliances_lag_3: 0.0138
- Appliances_rolling_mean_1h: 0.0033
- Appliances_rolling_std_1h: 0.0032
- Appliances_rolling_std_3h: 0.0027
- Appliances_lag_6: 0.0025
- hour_sin: 0.0024
- Appliances_lag_18: 0.0024
- Visibility: 0.0024
- lights: 0.0022
- Appliances_lag_12: 0.0021
- Appliances_rolling_mean_3h: 0.0020
- Windspeed: 0.0019
- hour_cos: 0.0019
- T4: 0.0017

## 5. Model Design
Baseline models:
- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- HistGradientBoosting Regressor

Deep learning models (PyTorch):
- LSTM Regressor
- GRU Regressor
- Input: sequences of engineered/scaled features
- Loss: MSE
- Optimizers explored: Adam, AdamW, RMSprop
- Regularization: dropout + early stopping

## 6. Results
Performance before optimization:
- LinearRegression: MAE=9.6705, RMSE=21.7029, MAPE=7.93%, R2=0.9076
- RandomForest: MAE=21.7848, RMSE=35.7060, MAPE=19.63%, R2=0.7498
- ExtraTrees: MAE=13.8218, RMSE=24.8906, MAPE=12.04%, R2=0.8784
- HistGradientBoosting: MAE=12.9057, RMSE=24.2440, MAPE=11.12%, R2=0.8847
- LSTM: MAE=25.0567, RMSE=47.5242, MAPE=21.69%, R2=0.5313
- GRU: MAE=20.4053, RMSE=40.9309, MAPE=17.25%, R2=0.6523

Generated result plots:
- reports/figures/pred_vs_actual_best_model.png
- reports/figures/residuals_best_model.png
- reports/figures/training_history_best_model.png (Used to detect underfitting/overfitting over epochs)
- reports/model_metrics.csv

## 7. Model Optimization
Optuna (TPE) was used for hyperparameter optimization with 25 trials over sequence length, hidden units, layers, dropout, learning rate, batch size, optimizer, weight decay, epoch budget, and early stopping patience.
Search space used:
- seq_len: 12-72 step 6
- hidden_size: 32-384 step 32
- num_layers: 1-4
- dropout: 0.05-0.5
- lr: 1e-6 to 5e-4 (log)
- batch_size: [32, 48, 64, 96, 128, 136, 148]
- optimizer: ['Adam', 'AdamW', 'RMSprop']
- weight_decay: 1e-8 to 1e-6 (log)
- epochs: 60-100 step 5
- patience: 4-8 step 1
- Best model before optimization: LinearRegression (RMSE=21.7029)
Best optimized deep model performance:
- Optimized model: MAE=16.3067, RMSE=32.8015, MAPE=14.99%, R2=0.7661
- RMSE change vs best pre-optimization model: +11.0986

## 8. Challenges and Solutions
- Challenge: Temporal leakage risk in preprocessing and split.
  - Solution: All transformations were fit on train first; chronological split maintained.
- Challenge: Spiky target values and outliers.
  - Solution: Data was smoothed using Exponential Moving Average (EMA) to preserve trends, and robust multi-scaler pipelines were tested.
- Challenge: Model overfitting in recurrent networks.
  - Solution: Dropout and early stopping with validation monitoring.

## 9. Conclusion
The final pipeline combines robust preprocessing, informative temporal feature engineering, baseline benchmarking, and tuned recurrent deep learning models. In this run, a tree/linear baseline achieved the lowest error, while deep models provided a strong comparative workflow but did not exceed the best baseline metric.

## 10. References
1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780.
2. Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. arXiv:1406.1078.
3. Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.
4. Chollet, F. (2021). Deep Learning with Python (2nd ed.). Manning.
5. Hyndman, R., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.).