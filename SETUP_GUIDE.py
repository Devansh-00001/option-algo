"""
OPTIONS SCALPING BOT - SETUP & CONFIGURATION GUIDE
====================================================

This guide walks you through setting up and configuring the ML-powered options
scalping bot for live trading.
"""

# ============================================================================
# 1. INSTALLATION
# ============================================================================

"""
Step 1: Install Required Dependencies

Run this command in your terminal:

pip install yfinance pandas numpy scikit-learn requests python-dotenv

For production deployment, also install:
pip install alpaca-trade-api python-dotenv

Key Dependencies:
- yfinance: Real-time stock/options data
- pandas/numpy: Data processing
- scikit-learn: Machine learning models
- requests: API calls
- alpaca-trade-api: Live trading execution
"""

# ============================================================================
# 2. API CONFIGURATION
# ============================================================================

"""
The bot supports multiple trading APIs:

A) PAPER TRADING (DEMO - Recommended for testing)
   - Alpaca Paper Trading: https://app.alpaca.markets
   - Zero fees, real-time data, same as live
   
   Setup:
   1. Create free account at https://app.alpaca.markets
   2. Get API keys from dashboard
   3. Set environment variables:
   
   export ALPACA_API_KEY="PK_xxxxxxxxxxxx"
   export ALPACA_SECRET_KEY="xxxxxxxxxxxxxxxxxxxxxxxxxxxx"

B) LIVE TRADING
   - Interactive Brokers
   - Alpaca (premium)
   - TD Ameritrade
   
   WARNING: Live trading carries real financial risk!
   Start small and test thoroughly with paper trading first.

C) OPTIONS DATA SOURCES
   - Yahoo Finance (free, included)
   - Alpaca (free with account)
   - IB (with Interactive Brokers account)
   - Polygon.io (requires API key)
"""

# ============================================================================
# 3. CONFIGURATION PARAMETERS
# ============================================================================

"""
Key Configuration Settings (in bot code):

TRADING PARAMETERS:
- SYMBOL: Underlying asset (SPY, QQQ, TSLA, etc.)
- OPTION_TYPE: 'call' or 'put'
- INITIAL_CAPITAL: Starting capital ($)
- RISK_PER_TRADE: % of capital risked per trade (2%)
- MAX_POSITION_SIZE: Max contracts per trade (5)
- STOP_LOSS_PERCENT: SL distance from entry (5%)
- TAKE_PROFIT_PERCENT: TP distance from entry (10%)

ML MODEL PARAMETERS:
- MODEL_TYPE: 'random_forest' or 'gradient_boosting'
- LOOKBACK_PERIOD: Historical bars for features (60 min)
- PREDICTION_HORIZON: Predict X minutes ahead (5 min)
- MIN_DATA_POINTS: Minimum training samples (100)

MARKET HOURS:
- MARKET_OPEN: 9.5 (9:30 AM ET)
- MARKET_CLOSE: 16.0 (4:00 PM ET)

RECOMMENDED STARTING VALUES:
- Use SPY or QQQ for liquid options
- Start with 5% risk per trade (conservative)
- Use 10-minute VWAP candles
- Test with paper account first!
"""

# ============================================================================
# 4. QUICK START
# ============================================================================

"""
A) PAPER TRADING (Recommended)

from options_scalping_bot import OptionsTradingBot

# Create bot instance
bot = OptionsTradingBot()

# Run for 60 minutes (demo/testing)
bot.run(duration_minutes=60)

This will:
1. Download 60 days of historical data
2. Train ML model (Gradient Boosting by default)
3. Generate real-time trading signals
4. Execute paper trades with stop loss/take profit
5. Log all activity and results

Output files:
- bot_results.json: Trade history and P&L


B) BACKTESTING

from options_scalping_bot import OptionsTradingBot, Config
import pandas as pd

# Modify Config for backtesting
Config.SYMBOL = 'QQQ'
Config.INITIAL_CAPITAL = 5000
Config.RISK_PER_TRADE = 0.03

# Run backtest
bot = OptionsTradingBot()
bot.run(duration_minutes=480)  # Run for 8 hours of market time

Check bot_results.json for performance metrics.
"""

# ============================================================================
# 5. FEATURES EXPLAINED
# ============================================================================

"""
MACHINE LEARNING MODEL:
The bot uses Gradient Boosting (XGBoost-like) to predict next 5-minute price.

Features Created:
1. Returns: Price % change
2. Volatility: 20-bar rolling std dev
3. Momentum: 10-bar price difference
4. RSI: Relative Strength Index (14-period)
5. MACD: Moving Average Convergence Divergence
6. MACD Signal: 9-bar EMA of MACD
7. Bollinger Bands: Position between bands
8. Volume Ratio: Current vol / 20-bar avg

Signal Generation:
- Buy Signal: Predicted price +1% or more
- Sell Signal: Predicted price -1% or more
- Confidence: Based on prediction magnitude

Position Management:
- Auto stop loss at 5% loss
- Auto take profit at 10% gain
- Max 5 contracts per position
- 2% risk per trade (adjustable)

Trade Execution:
- Options contracts (100 shares per contract)
- Instant entry/exit
- Automatic position sizing
- Real-time P&L tracking
"""

# ============================================================================
# 6. PERFORMANCE OPTIMIZATION
# ============================================================================

"""
For Better Results:

1. FEATURE ENGINEERING
   - Add more technical indicators
   - Include options-specific metrics (IV, delta, theta)
   - Add sentiment indicators
   - Incorporate news sentiment

2. MODEL IMPROVEMENTS
   - Use ensemble methods (voting classifier)
   - Try LSTM/RNN for time series
   - Implement online learning for live adaptation
   - Add adaptive stop loss/TP

3. RISK MANAGEMENT
   - Dynamic position sizing based on volatility
   - Portfolio-level risk limits
   - Correlation-based hedging
   - Time-decay aware exit strategy

4. EXECUTION
   - Smart order routing
   - Liquidity analysis
   - Price improvement
   - Multi-leg options strategies
"""

# ============================================================================
# 7. RISK WARNINGS & DISCLAIMERS
# ============================================================================

"""
⚠️  IMPORTANT - READ CAREFULLY

1. FINANCIAL RISK
   - Options trading involves significant risk
   - Leverage can amplify losses
   - Always use stop losses
   - Test with paper trading first

2. TECHNICAL RISK
   - API connections can fail
   - Orders may not fill as expected
   - Slippage during volatile markets
   - System crashes possible

3. MARKET RISK
   - Past performance ≠ future results
   - Models trained on historical data
   - Market regimes change
   - Unexpected events (earnings, news)

4. BEST PRACTICES
   ✓ Always test on paper first
   ✓ Start with small capital
   ✓ Use strict stop losses
   ✓ Monitor position regularly
   ✓ Keep emergency kill switch ready
   ✓ Never risk more than 2% per trade
   ✓ Maintain detailed logs
   ✓ Regular model retraining

5. DISCLAIMER
   This code is for educational purposes only. The author makes no
   representations about the accuracy of predictions or suitability for
   trading. Use at your own risk. Consult a financial advisor.
"""

# ============================================================================
# 8. TROUBLESHOOTING
# ============================================================================

"""
COMMON ISSUES:

1. "No data retrieved"
   - Check internet connection
   - Verify symbol is correct (e.g., SPY not "spy")
   - Check market hours
   - Try different data source

2. "Insufficient data for training"
   - Need at least 100 data points
   - Increase lookback period
   - Use lower interval (1m instead of 5m)

3. "API Authentication Failed"
   - Check API key format
   - Verify keys are not expired
   - Ensure correct environment variables set
   - Reset keys and try again

4. "Poor prediction accuracy"
   - Market conditions changed
   - Model needs retraining
   - Try different features
   - Increase training data size
   - Adjust confidence threshold

5. "Orders not executing"
   - Check account has buying power
   - Verify symbol has options
   - Check if market is open
   - Verify connection to broker API

6. "High slippage/unexpected prices"
   - Check bid-ask spread
   - Reduce position size
   - Use limit orders (implement this)
   - Avoid illiquid options
"""

# ============================================================================
# 9. LIVE TRADING CHECKLIST
# ============================================================================

"""
Before running LIVE (not paper):

PREPARATION:
☐ Tested on paper trading for at least 1 week
☐ Model win rate > 50% in backtests
☐ Risk per trade is <= 2% of capital
☐ Stop losses are in place and tested
☐ API keys properly configured
☐ Kill switch implemented and tested

MONITORING:
☐ Watch first 30 minutes of trading manually
☐ Monitor P&L constantly
☐ Check API connections regularly
☐ Review daily trade log
☐ Adjust parameters if needed

RISK LIMITS:
☐ Max 5% capital loss per day
☐ Max 10% capital loss per week
☐ Max position size limits set
☐ Time-of-day restrictions active

DOCUMENTATION:
☐ Keep detailed logs
☐ Record every trade reason
☐ Document parameter changes
☐ Track model performance metrics
"""

# ============================================================================
# 10. NEXT STEPS
# ============================================================================

"""
1. Run paper trading for 1 week
2. Analyze results in bot_results.json
3. Fine-tune parameters based on results
4. Implement additional features:
   - Options-specific Greeks calculations
   - IV rank/percentile filters
   - Earnings calendar integration
   - Advanced risk management
5. Deploy to VPS for 24/7 monitoring
6. Add alerts and notifications
7. Implement gradual capital scaling

For production deployment:
- Use cloud VPS (AWS, Digital Ocean, etc)
- Implement remote monitoring
- Add email/SMS alerts
- Use database for trade logging
- Set up redundant connections
"""

print(__doc__)
