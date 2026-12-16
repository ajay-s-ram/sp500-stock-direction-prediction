# S&P 500 Next-Day Direction Prediction with Random Forest & Walk-Forward Backtesting

A quantitative machine learning study investigating whether historical price action, multi-horizon momentum ratios, and directional trend counts can predict next-day directional movement (`Close_{t+1} > Close_t`) of the **S&P 500 Index (`^GSPC`)**.

---

## Project Overview

Financial time series are noisy, non-stationary, and prone to overfitting when evaluated with standard random train/test splits. This project builds an end-to-end empirical pipeline that:
1. Retrieves daily OHLCV market data (`2000–Present`) via `yfinance`.
2. Formulates next-day market direction as a binary classification task (`1` = Up, `0` = Down/Flat).
3. Evaluates models using an **expanding-window walk-forward backtest** (`start=2500` trading days, `step=250` days / ~1 trading year) to prevent look-ahead bias.
4. Engineers multi-horizon rolling features across **2, 5, 60, 250, and 1000 trading days** and applies **probability thresholding (`P(Up) >= 0.60`)** to isolate high-confidence predictions.

---

## Methodology

### 1. Target Formulation
For each trading day $t$:
$$\text{Target}_t = \mathbb{I}(\text{Close}_{t+1} > \text{Close}_t)$$

### 2. Feature Engineering (Multi-Horizon Signals)
To capture short-term mean reversion alongside medium- and long-term market regimes, two feature families are computed across horizons $h \in \{2, 5, 60, 250, 1000\}$:
- **Close Ratio (`Close_Ratio_h`):** Ratio of current closing price to the $h$-day simple moving average ($\text{Close}_t / \text{SMA}_h$).
- **Directional Trend (`Trend_h`):** Rolling sum of positive trading days over the preceding $h$ sessions (shifted by 1 day to strictly avoid data leakage).

### 3. Walk-Forward Backtesting & Confidence Filtering
- **Model:** `RandomForestClassifier` (`n_estimators=200`, `min_samples_split=50`).
- **Validation:** Expanding training window advancing in 250-day (~1-year) steps, ensuring all predictions are strictly out-of-sample.
- **Probability Thresholding:** Uses `predict_proba()` with a `0.60` decision threshold rather than the default `0.50` cutoff, trading only when the ensemble exhibits higher directional conviction.

---

## Experimental Results

| Experiment | Predictors | Decision Rule | Out-of-Sample Precision | Natural Base Rate (`Target=1`) | Positive Signals (`Pred=1`) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **1. Single-Split Baseline** | Raw OHLCV | Default (`0.50`) | `50.00%` | — | Last 100 days |
| **2. Walk-Forward Baseline** | Raw OHLCV | Default (`0.50`) | `53.68%` | `54.49%` | `1,917 / 4,280` |
| **3. Feature-Engineered + Threshold** | Multi-Horizon Ratios & Trends | High Confidence (`>= 0.60`) | `53.59%` | `53.96%` | `474 / 3,280` |

### Key Takeaways & Critical Analysis
- **Leak-Free Evaluation:** Replacing a single static 100-day holdout (`50.00%` precision) with a 4,280-day walk-forward backtest (`53.68%` precision) provides a far more reliable estimate of out-of-sample behavior across multiple market cycles (dot-com aftermath, 2008 GFC, 2020 COVID shock, and post-2022 rate cycles).
- **Efficiency of Daily Index Returns:** Even with multi-horizon trend features and a `0.60` probability cutoff, precision closely tracks the natural upward drift of the S&P 500 (`~54%`), consistent with weak-form market efficiency at daily horizons.
- **Selectivity vs. Coverage:** Raising the probability threshold from `0.50` to `0.60` reduces trade frequency from ~45% of days to ~14.5% (`474` sessions), demonstrating how probability calibration controls trade selectivity.

---

## Future Improvements
- **Richer Feature Space:** Incorporate realized volatility (ATR, rolling standard deviation), cross-asset macro indicators (VIX, 10Y Treasury yields), and volume-weighted momentum.
- **Model & Calibration Exploration:** Benchmark Gradient Boosted Decision Trees (`XGBoost`, `LightGBM`) with probability calibration (`CalibratedClassifierCV`) and rolling (fixed-window) training to adapt faster to regime shifts.
- **Risk-Adjusted Trading Simulation:** Extend evaluation beyond precision to cumulative returns, Sharpe ratio, maximum drawdown, and transaction cost sensitivity.

---

## Repository Structure

```text
├── notebooks/
│   └── sp500_random_forest_backtest.ipynb   # Main analysis, feature engineering & backtest
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
```

## Quickstart

```bash
git clone https://github.com/ajay-s-ram/sp500-direction-prediction.git
cd sp500-direction-prediction
pip install -r requirements.txt
jupyter notebook notebooks/sp500_random_forest_backtest.ipynb
```
