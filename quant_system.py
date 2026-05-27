import yfinance as yf
import requests
import pandas as pd
import numpy as np
import ta
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
pipeline = None
try:
    from transformers import pipeline as _pipeline
    pipeline = _pipeline
except Exception:
    # transformers (and its dependency tokenizers) may be incompatible.
    # Sentiment analysis will be skipped.
    pipeline = None
import torch
import plotly.graph_objects as plotly_go
from plotly.subplots import make_subplots
from backtesting import Backtest, Strategy
import warnings
import logging
import sys
from datetime import datetime, timedelta

# Suppress warnings for clean output
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

class MLStrategy(Strategy):
    """Backtesting strategy utilizing the pre-calculated ML signals.
    Signal mapping: 1 = BUY, 0 = HOLD, -1 = SELL."""
    def init(self):
        self.signal = self.I(lambda x: x, self.data.ML_Signal)

    def next(self):
        if self.signal[-1] == 1 and not self.position:
            self.buy()
        elif self.signal[-1] == -1 and self.position:
            self.position.close()
            self.sell()
        # HOLD (signal == 0): do nothing

class QuantAlphaSystem:
    def __init__(self, ticker: str, start_date: str, end_date: str):
        self.ticker_sym = ticker
        self.start_date = start_date
        self.end_date = end_date

        # --- Custom Session to bypass Yahoo rate limits / 404 blocks ---
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': '*/*',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive'
        })

        # Pass the masked session to the Ticker object
        self.ticker = yf.Ticker(ticker, session=self.session)

        self.df = pd.DataFrame()
        self.fundamentals = {}
        self.sentiment_score = 0.0
        self.ml_confidence = 0.0
        self.recommendation = "HOLD"
        self.cv_accuracy = 0.0
        self.class_probabilities = {'BUY': 0.0, 'HOLD': 0.0, 'SELL': 0.0}
        self.composite_score = 0.0
        self.composite_breakdown = {}
        self.feature_importances = []
        self.device = 0 if torch.cuda.is_available() else -1  # Auto-detect GPU for FinBERT

    def fetch_data(self):
        """Phase 1 Data: Fetch historical data and prep."""
        print(f"[*] Fetching market data for {self.ticker_sym}...")
        self.df = self.ticker.history(start=self.start_date, end=self.end_date)
        if self.df.empty:
            raise ValueError(f"No data found for ticker: {self.ticker_sym}. Please check the symbol or your network connection.")
        self.df.dropna(inplace=True)

    def compute_technicals(self):
        """Phase 1 TA: Compute comprehensive technical indicators (22+ features)."""
        print("[*] Computing Technical Indicators...")
        df = self.df

        # --- Trend Indicators ---
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        df['SMA_200'] = ta.trend.sma_indicator(df['Close'], window=200)
        df['EMA_12'] = ta.trend.ema_indicator(df['Close'], window=12)
        df['EMA_20'] = ta.trend.ema_indicator(df['Close'], window=20)
        df['EMA_26'] = ta.trend.ema_indicator(df['Close'], window=26)

        # MACD
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()
        df['MACD_Diff'] = macd.macd_diff()

        # ADX - Trend Strength
        df['ADX'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)

        # CCI - Commodity Channel Index
        df['CCI'] = ta.trend.cci(df['High'], df['Low'], df['Close'], window=20)

        # --- Momentum Indicators ---
        df['RSI'] = ta.momentum.rsi(df['Close'], window=14)

        # Stochastic Oscillator
        stoch = ta.momentum.StochasticOscillator(df['High'], df['Low'], df['Close'], window=14, smooth_window=3)
        df['Stoch_K'] = stoch.stoch()
        df['Stoch_D'] = stoch.stoch_signal()

        # Williams %R
        df['Williams_R'] = ta.momentum.williams_r(df['High'], df['Low'], df['Close'], lbp=14)

        # Rate of Change
        df['ROC'] = ta.momentum.roc(df['Close'], window=10)

        # --- Volatility Indicators ---
        bollinger = ta.volatility.BollingerBands(df['Close'])
        df['BB_High'] = bollinger.bollinger_hband()
        df['BB_Low'] = bollinger.bollinger_lband()
        df['BB_Width'] = (df['BB_High'] - df['BB_Low']) / df['Close']  # Normalized width
        df['ATR'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)

        # Rolling Volatility
        df['Volatility_10d'] = df['Close'].pct_change().rolling(window=10).std()
        df['Volatility_20d'] = df['Close'].pct_change().rolling(window=20).std()

        # --- Volume Indicators ---
        df['OBV'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        df['MFI'] = ta.volume.money_flow_index(df['High'], df['Low'], df['Close'], df['Volume'], window=14)
        df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA_20']

        # --- Price-derived features ---
        df['Return_1d'] = df['Close'].pct_change(1)
        df['Return_3d'] = df['Close'].pct_change(3)
        df['Return_5d'] = df['Close'].pct_change(5)
        df['Return_10d'] = df['Close'].pct_change(10)

        # VWAP proxy (cumulative within session approximation)
        df['VWAP_Proxy'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()

        # Clean NaN values generated by windows
        df.bfill(inplace=True)

        # Weighted Technical Score (Latest Row) — normalised to [-1, +1]
        latest = df.iloc[-1]
        score = 0
        max_score = 9  # max possible absolute score

        if latest['Close'] > latest['SMA_50']: score += 2
        if latest['SMA_50'] > latest['SMA_200']: score += 3  # Strong trend weight
        if latest['RSI'] < 30: score += 2  # Oversold
        elif latest['RSI'] > 70: score -= 2  # Overbought
        if latest['MACD'] > latest['MACD_Signal']: score += 2

        self.tech_score = score
        self.tech_score_normalized = max(-1.0, min(1.0, score / max_score))

    def compute_fundamentals(self):
        """Phase 2 Fundamentals: Extract and classify fundamental health."""
        print("[*] Analyzing Fundamentals...")
        info = self.ticker.info
        self.fundamentals = {
            'PE_Ratio': info.get('trailingPE', 'N/A'),
            'Forward_PE': info.get('forwardPE', 'N/A'),
            'PEG_Ratio': info.get('pegRatio', 'N/A'),
            'Profit_Margin': info.get('profitMargins', 'N/A'),
            'ROE': info.get('returnOnEquity', 'N/A'),
            'Debt_to_Equity': info.get('debtToEquity', 'N/A'),
            'Market_Cap': info.get('marketCap', 'N/A')
        }

        # Valuation Logic — also produce a normalised score in [-1, +1]
        pe = self.fundamentals['PE_Ratio']
        if isinstance(pe, (int, float)):
            if pe < 15:
                self.valuation = "Undervalued"
                self.fundamental_score = 1.0
            elif pe > 25:
                self.valuation = "Overvalued"
                self.fundamental_score = -1.0
            else:
                self.valuation = "Fairly Valued"
                # Linear interpolation: 15 → +1, 25 → -1
                self.fundamental_score = 1.0 - 2.0 * (pe - 15) / 10
        else:
            self.valuation = "Unknown"
            self.fundamental_score = 0.0

    def analyze_sentiment(self):
        """Phase 3 Sentiment: NLP on recent news using FinBERT."""
        print("[*] Processing Financial Sentiment via FinBERT...")
        if pipeline is None:
            self.sentiment_summary = "Neutral (transformers unavailable)"
            self.sentiment_score = 0.0
            return

        news = self.ticker.news
        if not news:
            self.sentiment_summary = "Neutral (No recent news)"
            self.sentiment_score = 0.0
            return

        texts = [article['title'] for article in news if 'title' in article]

        try:
            # FinBERT model optimized for financial text
            nlp = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=self.device)
            results = nlp(texts)

            score = 0
            for res in results:
                if res['label'] == 'positive': score += res['score']
                elif res['label'] == 'negative': score -= res['score']

            self.sentiment_score = score / len(texts) if texts else 0

            if self.sentiment_score > 0.2: self.sentiment_summary = "Positive"
            elif self.sentiment_score < -0.2: self.sentiment_summary = "Negative"
            else: self.sentiment_summary = "Neutral"

        except Exception:
            print("[*] Sentiment analysis bypassed (Model load failed or offline).")
            self.sentiment_summary = "Neutral (Model Error)"
            self.sentiment_score = 0.0

    def train_predict_model(self):
        """Phase 4 AI Prediction: 3-class XGBoost (BUY/HOLD/SELL) with CV + tuning."""
        print("[*] Training 3-Class ML Predictive Model (XGBoost)...")

        features = [
            'RSI', 'MACD', 'MACD_Diff', 'ATR', 'OBV', 'SMA_20', 'SMA_50',
            'EMA_12', 'EMA_26', 'ADX', 'CCI', 'Stoch_K', 'Stoch_D',
            'Williams_R', 'ROC', 'BB_Width', 'MFI', 'Volume_Ratio',
            'Volatility_10d', 'Volatility_20d',
            'Return_1d', 'Return_3d', 'Return_5d', 'Return_10d',
        ]

        # ---- 3-class target ----
        # Forward 5-day return
        self.df['Fwd_Return_5d'] = self.df['Close'].shift(-5) / self.df['Close'] - 1.0
        threshold = 0.02  # ±2%

        # Class: 0 = SELL, 1 = HOLD, 2 = BUY
        conditions = [
            self.df['Fwd_Return_5d'] < -threshold,
            self.df['Fwd_Return_5d'] > threshold,
        ]
        choices = [0, 2]
        self.df['Target_3c'] = np.select(conditions, choices, default=1)

        # Prepare training data (drop rows where forward return is NaN)
        train_df = self.df.dropna(subset=['Fwd_Return_5d']).copy()
        train_df = train_df.dropna(subset=features)

        if len(train_df) < 100:
            print("[!] Not enough data to train ML model reliably.")
            self.ml_confidence = 0.0
            self.recommendation = "HOLD"
            self.cv_accuracy = 0.0
            self.class_probabilities = {'BUY': 33.3, 'HOLD': 33.3, 'SELL': 33.3}
            # Generate neutral signals for backtesting
            self.df['ML_Signal'] = 0
            return

        X = train_df[features]
        y = train_df['Target_3c']

        # ---- Cross-Validation ----
        print("[*] Running TimeSeriesSplit cross-validation...")
        tscv = TimeSeriesSplit(n_splits=5)

        # ---- Hyperparameter Tuning via GridSearchCV ----
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
        }

        base_model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=3,
            eval_metric='mlogloss',
            random_state=42,
            use_label_encoder=False,
        )

        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=tscv,
            scoring='accuracy',
            n_jobs=-1,
            verbose=0,
        )

        print("[*] Running GridSearchCV (this may take 30-60 seconds)...")
        grid_search.fit(X, y)

        best_model = grid_search.best_estimator_
        self.cv_accuracy = grid_search.best_score_ * 100
        print(f"[✓] Best CV Accuracy: {self.cv_accuracy:.1f}%")
        print(f"[✓] Best Params: {grid_search.best_params_}")

        # ---- Feature Importance ----
        importances = best_model.feature_importances_
        feat_imp = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
        self.feature_importances = feat_imp[:10]

        # ---- Predict current state ----
        current_features = self.df[features].iloc[-1:]
        prob = best_model.predict_proba(current_features)[0]  # [SELL, HOLD, BUY]

        self.class_probabilities = {
            'SELL': prob[0] * 100,
            'HOLD': prob[1] * 100,
            'BUY': prob[2] * 100,
        }

        # ML signal normalised to [-1, +1]:  BUY_prob - SELL_prob
        self.ml_signal_normalized = prob[2] - prob[0]

        # Pick the highest-probability class as the raw ML recommendation
        class_map = {0: 'SELL', 1: 'HOLD', 2: 'BUY'}
        predicted_class = int(best_model.predict(current_features)[0])
        self.ml_recommendation = class_map[predicted_class]
        self.ml_confidence = max(prob) * 100

        # ---- Generate Historical Signals for Backtesting ----
        all_preds = best_model.predict(self.df[features])
        # Map: 0 (SELL) → -1, 1 (HOLD) → 0, 2 (BUY) → 1
        signal_map = {0: -1, 1: 0, 2: 1}
        self.df['ML_Signal'] = pd.Series(all_preds, index=self.df.index).map(signal_map).fillna(0).astype(int)

    def compute_composite_score(self):
        """Combine ML, Technical, Fundamental, and Sentiment into a weighted score."""
        print("[*] Computing Ensemble Composite Score...")

        weights = {
            'ML': 0.40,
            'Technical': 0.25,
            'Fundamental': 0.15,
            'Sentiment': 0.20,
        }

        ml_score = getattr(self, 'ml_signal_normalized', 0.0)
        tech_score = getattr(self, 'tech_score_normalized', 0.0)
        fund_score = getattr(self, 'fundamental_score', 0.0)
        sent_score = max(-1.0, min(1.0, self.sentiment_score))  # Clamp to [-1, 1]

        self.composite_breakdown = {
            'ML': ml_score,
            'Technical': tech_score,
            'Fundamental': fund_score,
            'Sentiment': sent_score,
        }

        self.composite_score = (
            weights['ML'] * ml_score +
            weights['Technical'] * tech_score +
            weights['Fundamental'] * fund_score +
            weights['Sentiment'] * sent_score
        )

        # Final recommendation from composite
        if self.composite_score > 0.2:
            self.recommendation = "BUY"
        elif self.composite_score < -0.2:
            self.recommendation = "SELL"
        else:
            self.recommendation = "HOLD"

    def calculate_risk(self):
        """Phase 6 Risk: Dynamic ATR-based risk management."""
        latest_close = self.df['Close'].iloc[-1]
        latest_atr = self.df['ATR'].iloc[-1]

        self.entry = latest_close

        if self.recommendation == "BUY":
            self.stop_loss = self.entry - (1.5 * latest_atr)
            self.take_profit = self.entry + (3.0 * latest_atr)
        elif self.recommendation == "SELL":
            self.stop_loss = self.entry + (1.5 * latest_atr)
            self.take_profit = self.entry - (3.0 * latest_atr)
        else:
            self.stop_loss = 0
            self.take_profit = 0

        self.risk_reward = abs(self.take_profit - self.entry) / abs(self.entry - self.stop_loss) if self.stop_loss != 0 else 0

    def run_backtest(self):
        """Phase 5 Backtesting: Evaluate ML strategy historically."""
        print("[*] Running Historical Backtest...")
        if 'ML_Signal' not in self.df.columns:
            self.stats = {'Return [%]': 0, 'Win Rate [%]': 0, 'Max. Drawdown [%]': 0, '# Trades': 0}
            return

        bt = Backtest(self.df, MLStrategy, cash=100000, commission=.002, exclusive_orders=True)
        self.stats = bt.run()

    def generate_dashboard(self):
        """Phase 7 Visualization: Interactive Plotly Chart."""
        print("[*] Generating Visualizations (Opening in Browser)...")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            vertical_spacing=0.03, subplot_titles=(f'{self.ticker_sym} Price & BB', 'Volume'),
                            row_width=[0.2, 0.7])

        # Candlestick
        fig.add_trace(plotly_go.Candlestick(x=self.df.index, open=self.df['Open'], high=self.df['High'],
                                            low=self.df['Low'], close=self.df['Close'], name='Price'), row=1, col=1)

        # Moving Averages & BB
        fig.add_trace(plotly_go.Scatter(x=self.df.index, y=self.df['SMA_50'], line=dict(color='blue', width=1), name='SMA 50'), row=1, col=1)
        fig.add_trace(plotly_go.Scatter(x=self.df.index, y=self.df['BB_High'], line=dict(color='gray', width=1, dash='dot'), name='BB High'), row=1, col=1)
        fig.add_trace(plotly_go.Scatter(x=self.df.index, y=self.df['BB_Low'], line=dict(color='gray', width=1, dash='dot'), name='BB Low'), row=1, col=1)

        # Volume
        fig.add_trace(plotly_go.Bar(x=self.df.index, y=self.df['Volume'], name='Volume', marker_color='rgba(100, 150, 250, 0.5)'), row=2, col=1)

        fig.update_layout(title=f'QuantAlpha Analysis Dashboard - {self.ticker_sym}', xaxis_rangeslider_visible=False, template='plotly_dark')
        fig.show()

    def generate_report(self):
        """Phase 8 Output Format: Professional Terminal Report."""
        print("\n" + "=" * 60)
        print(" " * 15 + "AI STOCK ANALYSIS REPORT")
        print("=" * 60)
        print(f"  Stock:              {self.ticker_sym}")
        print(f"  Current Price:      {self.df['Close'].iloc[-1]:.2f}")
        print(f"  Trend (50/200):     {'Bullish' if self.df['SMA_50'].iloc[-1] > self.df['SMA_200'].iloc[-1] else 'Bearish'}")
        print(f"  Sentiment:          {self.sentiment_summary} (Score: {self.sentiment_score:.2f})")
        print(f"  Risk Volatility:    {self.df['ATR'].iloc[-1]:.2f} (ATR)")
        print("-" * 60)

        # --- ML Model Performance ---
        print("  ML MODEL (3-Class XGBoost)")
        print(f"  Cross-Val Accuracy: {self.cv_accuracy:.1f}%")
        print(f"  ML Prediction:      {self.ml_recommendation} ({self.ml_confidence:.1f}% confidence)")
        print(f"    BUY  Probability: {self.class_probabilities['BUY']:.1f}%")
        print(f"    HOLD Probability: {self.class_probabilities['HOLD']:.1f}%")
        print(f"    SELL Probability: {self.class_probabilities['SELL']:.1f}%")
        print("-" * 60)

        # --- Top Feature Importances ---
        if self.feature_importances:
            print("  TOP FEATURES DRIVING PREDICTION")
            for i, (feat, imp) in enumerate(self.feature_importances[:7], 1):
                bar = "█" * int(imp * 100)
                print(f"    {i}. {feat:<18s} {imp:.3f}  {bar}")
        print("-" * 60)

        # --- Composite Score Breakdown ---
        print("  ENSEMBLE COMPOSITE SCORE")
        print(f"    ML Signal    (40%): {self.composite_breakdown.get('ML', 0):+.3f}")
        print(f"    Technical    (25%): {self.composite_breakdown.get('Technical', 0):+.3f}")
        print(f"    Fundamental  (15%): {self.composite_breakdown.get('Fundamental', 0):+.3f}")
        print(f"    Sentiment    (20%): {self.composite_breakdown.get('Sentiment', 0):+.3f}")
        print(f"    ─────────────────────────────")
        print(f"    COMPOSITE SCORE:    {self.composite_score:+.3f}")
        print("-" * 60)

        print(f"  Technical Score:    {self.tech_score}/9")
        print(f"  Valuation:          {self.valuation} (PE: {self.fundamentals.get('PE_Ratio', 'N/A')})")
        print("-" * 60)

        # --- Final Recommendation ---
        rec_color = {'BUY': '🟢', 'SELL': '🔴', 'HOLD': '🟡'}.get(self.recommendation, '⚪')
        print(f"  {rec_color} RECOMMENDATION:   {self.recommendation}")
        if self.recommendation != "HOLD":
            print(f"  Suggested Entry:    {self.entry:.2f}")
            print(f"  Stop Loss (1.5x):   {self.stop_loss:.2f}")
            print(f"  Take Profit (3x):   {self.take_profit:.2f}")
            print(f"  Risk/Reward:        1 : {self.risk_reward:.2f}")
        else:
            print(f"  Current Price:      {self.entry:.2f}")
            print(f"  Action:             No trade — wait for clearer signal")
        print("-" * 60)

        print("  BACKTEST PERFORMANCE (ML Strategy)")
        print(f"  Return [%]:         {self.stats.get('Return [%]', 0):.2f}%")
        print(f"  Win Rate [%]:       {self.stats.get('Win Rate [%]', 0):.2f}%")
        print(f"  Max Drawdown [%]:   {self.stats.get('Max. Drawdown [%]', 0):.2f}%")
        print(f"  Total Trades:       {self.stats.get('# Trades', 0)}")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    print("=" * 60)
    print("        QUANT-ALPHA SYSTEM INITIALIZATION (v2.0)")
    print("=" * 60)

    # Dynamically calculate dates (Last 3 years up to today)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=365 * 3)).strftime('%Y-%m-%d')

    while True:
        try:
            # Interactive User Prompt
            print("\nExamples: AAPL (Apple), TSLA (Tesla), RELIANCE.NS (Reliance India)")
            user_input = input("Enter a Ticker Symbol (or type 'quit' to exit): ").strip().upper()

            if user_input == 'QUIT' or user_input == 'Q':
                print("Exiting Quant-Alpha System. Goodbye.")
                sys.exit(0)

            if not user_input:
                print("[!] Ticker symbol cannot be empty.")
                continue

            # Initialize system with dynamic input
            system = QuantAlphaSystem(ticker=user_input, start_date=start_date, end_date=end_date)

            # Execute Pipeline
            system.fetch_data()
            system.compute_technicals()
            system.compute_fundamentals()
            system.analyze_sentiment()
            system.train_predict_model()
            system.compute_composite_score()
            system.calculate_risk()
            system.run_backtest()

            # Output
            system.generate_report()
            system.generate_dashboard()

        except ValueError as ve:
            print(f"\n[!] Data Error: {ve}")
            print("[*] Please ensure you are using the correct Yahoo Finance ticker symbol.")
        except KeyboardInterrupt:
            print("\nExiting Quant-Alpha System. Goodbye.")
            sys.exit(0)
        except Exception as e:
            print(f"\n[!] An unexpected error occurred: {e}")