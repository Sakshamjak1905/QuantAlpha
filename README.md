# QuantAlpha: Ensemble Machine Learning Trading & Stock Intelligence System

QuantAlpha is a high-performance quantitative analysis and stock prediction engine built in Python. It aggregates historical market data, fundamental metrics, financial news sentiment, and technical indicators to train a robust multi-class machine learning model (XGBoost) for predicting stock direction. 

The system features dynamic backtesting, risk management rules, and displays interactive analytical dashboards for traders and researchers.

---

## 🚀 Key Features

1. **Market Data Ingestion**: Seamless ingestion of historical daily stock data from Yahoo Finance (`yfinance`) with custom HTTP headers to bypass rate limits.
2. **22+ Technical Indicators**: Automated calculation of standard trend, momentum, volatility, and volume indicators (including SMA, EMA, MACD, ADX, CCI, RSI, Stochastic, Williams %R, ROC, Bollinger Bands, ATR, OBV, MFI, and Volume ratios).
3. **Fundamental Analysis**: Automatic extraction and evaluation of fundamental ratios (P/E, Forward P/E, PEG, Profit Margins, ROE, Debt/Equity, and Market Cap) to determine stock valuation.
4. **NLP Sentiment Analysis**: Leverages FinBERT (a BERT model fine-tuned for financial sentiment) to analyze recent financial news headlines and calculate normalized sentiment scores.
5. **AI Predictive Engine**: Trains a 3-class XGBoost classifier (`BUY`, `HOLD`, `SELL`) utilizing hyperparameter optimization (`GridSearchCV`) and time-series cross-validation (`TimeSeriesSplit`).
6. **Ensemble Decision System**: Combines ML predictions, technical strength, fundamental health, and news sentiment into a weighted ensemble composite score.
7. **ATR Risk Management**: Calculates entry points, dynamic stop-loss (1.5x ATR), and take-profit (3.0x ATR) levels based on market volatility.
8. **Historical Backtesting**: Runs simulations on historical data to evaluate performance, calculating returns, win rate, maximum drawdown, and trade counts.
9. **Interactive Dashboard**: Generates a web-based dark-theme Plotly dashboard showing Candlesticks, Moving Averages, Bollinger Bands, and Volume charts.

---

## 🛠️ Tech Stack

* **Core**: Python 3.8+
* **Machine Learning**: `xgboost`, `scikit-learn`
* **Deep Learning & NLP**: `torch` (PyTorch), `transformers` (Hugging Face FinBERT)
* **Financial Libraries**: `yfinance`, `ta` (Technical Analysis library), `backtesting`
* **Data Processing**: `pandas`, `numpy`
* **Visualization**: `plotly`

---

## 📦 Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/QuantAlpha.git
   cd QuantAlpha
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   python -m venv .venv
   # On Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📈 Usage

Run the main application script:

```bash
python quant_system.py
```

Upon execution, the terminal will prompt you to enter a stock ticker (e.g., `AAPL` for Apple, `TSLA` for Tesla, or `RELIANCE.NS` for Reliance Industries):

1. The script will fetch the last 3 years of daily market data.
2. It will download recent news, run FinBERT sentiment scoring, and query fundamentals.
3. The machine learning model will perform grid search hyperparameter tuning and train.
4. A professional terminal report is displayed showing model accuracy, predictions, risk parameters, and backtest history.
5. An interactive Plotly dashboard will automatically open in your default web browser.

---

## 📊 Sample Output (Console Report)

```text
============================================================
               AI STOCK ANALYSIS REPORT
============================================================
  Stock:              AAPL
  Current Price:      185.30
  Trend (50/200):     Bullish
  Sentiment:          Positive (Score: 0.42)
  Risk Volatility:    3.12 (ATR)
------------------------------------------------------------
  ML MODEL (3-Class XGBoost)
  Cross-Val Accuracy: 67.4%
  ML Prediction:      BUY (72.1% confidence)
    BUY  Probability: 72.1%
    HOLD Probability: 18.4%
    SELL Probability: 9.5%
------------------------------------------------------------
  TOP FEATURES DRIVING PREDICTION
    1. Return_5d          0.145  ██████████████
    2. RSI                0.120  ████████████
    3. Volatility_10d     0.098  █████████
    4. MACD_Diff          0.082  ████████
------------------------------------------------------------
  ENSEMBLE COMPOSITE SCORE
    ML Signal    (40%): +0.626
    Technical    (25%): +0.444
    Fundamental  (15%): -0.150
    Sentiment    (20%): +0.420
    ─────────────────────────────
    COMPOSITE SCORE:    +0.328
------------------------------------------------------------
  🟢 RECOMMENDATION:   BUY
  Suggested Entry:    185.30
  Stop Loss (1.5x):   180.62
  Take Profit (3x):   194.66
  Risk/Reward:        1 : 2.00
------------------------------------------------------------
  BACKTEST PERFORMANCE (ML Strategy)
  Return [%]:         41.25%
  Win Rate [%]:       58.33%
  Max Drawdown [%]:   -12.45%
  Total Trades:       24
============================================================
```

---

## 🛡️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
