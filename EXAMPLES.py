"""
QUICK START GUIDE - Options Scalping Bot with ML
================================================

Practical examples to get started with the trading bot.
"""

# ============================================================================
# EXAMPLE 1: Paper Trading (Recommended for Testing)
# ============================================================================

def example_paper_trading():
    """
    Run paper (demo) trading for 1 hour
    No real money at risk - perfect for testing
    """
    from options_scalping_bot import OptionsTradingBot, Config
    
    # Configure
    Config.SYMBOL = 'SPY'  # S&P 500 ETF - highly liquid options
    Config.OPTION_TYPE = 'call'
    Config.INITIAL_CAPITAL = 10000  # Start with $10k
    Config.RISK_PER_TRADE = 0.02  # 2% per trade
    Config.MAX_POSITION_SIZE = 3  # Max 3 contracts
    
    # Create and run bot
    bot = OptionsTradingBot()
    bot.run(duration_minutes=60)  # Run for 1 hour
    
    # Results saved to: bot_results.json
    print("Trading complete! Check bot_results.json for details")


# ============================================================================
# EXAMPLE 2: Backtesting Strategy Before Live Trading
# ============================================================================

def example_backtest_strategy():
    """
    Backtest strategy on historical data
    See how it would have performed in the past
    """
    from backtester import Backtester
    import yfinance as yf
    from datetime import datetime, timedelta
    
    # Download historical data (30 days of 1-minute bars)
    print("Downloading historical data...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    df = yf.download(
        'QQQ',  # Nasdaq ETF
        start=start_date,
        end=end_date,
        interval='1m'
    )
    
    # Generate sample trading signals
    # In production, these come from your ML model
    signals = []
    
    # Simple rule: Buy on 5% drops, sell on 3% gains
    for i in range(1, len(df)):
        price_change = (df.iloc[i]['Close'] - df.iloc[i-1]['Close']) / df.iloc[i-1]['Close']
        
        if price_change <= -0.05 and len([s for s in signals if s['action'] == 'BUY']) <= len([s for s in signals if s['action'] == 'SELL']):
            signals.append({
                'timestamp': df.index[i],
                'action': 'BUY',
                'quantity': 1
            })
        
        elif price_change >= 0.03 and len([s for s in signals if s['action'] == 'BUY']) > len([s for s in signals if s['action'] == 'SELL']):
            signals.append({
                'timestamp': df.index[i],
                'action': 'SELL',
                'quantity': 1
            })
    
    # Run backtest
    print("Running backtest...")
    bt = Backtester(initial_capital=10000)
    metrics = bt.run_backtest(df, signals)
    
    # Print results
    print("\n" + "="*60)
    print("BACKTEST RESULTS - QQQ Options")
    print("="*60)
    print(f"Total Trades: {metrics['total_trades']}")
    print(f"Winning Trades: {metrics['winning_trades']}")
    print(f"Losing Trades: {metrics['losing_trades']}")
    print(f"Win Rate: {metrics['win_rate']:.1f}%")
    print(f"Total P&L: ${metrics['total_pnl']:.2f}")
    print(f"Return: {metrics['total_return_percent']:.2f}%")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2f}%")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print("="*60)
    
    # Export results
    bt.export_results()
    bt.plot_results()


# ============================================================================
# EXAMPLE 3: Custom ML Model Training
# ============================================================================

def example_train_custom_model():
    """
    Train custom ML model on your data
    Use with better features for improved predictions
    """
    from options_scalping_bot import MLModel
    import yfinance as yf
    from datetime import datetime, timedelta
    
    # Download training data
    print("Downloading training data...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)  # 90 days
    
    df = yf.download(
        'SPY',
        start=start_date,
        end=end_date,
        interval='1m'
    )
    
    # Create and train model
    print("Training ML model...")
    model = MLModel(model_type='gradient_boosting')
    
    success = model.train(df)
    
    if success:
        print("✓ Model trained successfully!")
        print(f"  - Trained on {len(df)} data points")
        print(f"  - Model type: Gradient Boosting")
        print("  - Ready for predictions")
        
        # Test prediction
        latest_price = df['Close'].iloc[-1]
        prediction = model.predict(df)
        
        if prediction:
            price_change = (prediction - latest_price) / latest_price * 100
            print(f"\nCurrent Price: ${latest_price:.2f}")
            print(f"Predicted Price (5min ahead): ${prediction:.2f}")
            print(f"Expected Change: {price_change:.2f}%")
    else:
        print("✗ Model training failed")


# ============================================================================
# EXAMPLE 4: Live Trading with Real API (Advanced)
# ============================================================================

def example_live_trading():
    """
    Live trading setup with Alpaca API
    WARNING: This uses REAL MONEY - use paper trading first!
    """
    from options_scalping_bot import OptionsTradingBot, Config
    import os
    
    # Set API credentials (get from https://app.alpaca.markets)
    os.environ['ALPACA_API_KEY'] = 'YOUR_PAPER_API_KEY'
    os.environ['ALPACA_SECRET_KEY'] = 'YOUR_PAPER_SECRET_KEY'
    
    # Configure for aggressive scalping
    Config.SYMBOL = 'SPY'
    Config.OPTION_TYPE = 'call'
    Config.INITIAL_CAPITAL = 50000  # Larger account for options
    Config.RISK_PER_TRADE = 0.01  # 1% (conservative)
    Config.MAX_POSITION_SIZE = 5
    Config.STOP_LOSS_PERCENT = 0.03  # 3% stop loss
    Config.TAKE_PROFIT_PERCENT = 0.05  # 5% take profit
    
    # IMPORTANT: Test with paper trading first!
    bot = OptionsTradingBot()
    
    # Run for full trading day (6.5 hours)
    # Comment out duration to run indefinitely
    bot.run(duration_minutes=6.5 * 60)


# ============================================================================
# EXAMPLE 5: Parameter Optimization
# ============================================================================

def example_parameter_optimization():
    """
    Test different parameters to find optimal settings
    """
    from options_scalping_bot import OptionsTradingBot, Config
    from backtester import Backtester
    import yfinance as yf
    from datetime import datetime, timedelta
    
    # Download test data once
    print("Downloading historical data...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=60)
    
    df = yf.download(
        'QQQ',
        start=start_date,
        end=end_date,
        interval='1m'
    )
    
    # Test different risk parameters
    risk_levels = [0.01, 0.02, 0.03]  # 1%, 2%, 3% per trade
    tp_levels = [0.05, 0.10, 0.15]    # 5%, 10%, 15% take profit
    
    results = []
    
    for risk in risk_levels:
        for tp in tp_levels:
            print(f"\nTesting: Risk={risk*100:.0f}%, TP={tp*100:.0f}%")
            
            Config.RISK_PER_TRADE = risk
            Config.TAKE_PROFIT_PERCENT = tp
            
            # Train model and generate signals
            from options_scalping_bot import MLModel, SignalGenerator
            
            model = MLModel()
            if not model.train(df):
                continue
            
            # Generate trading signals
            signals = []
            for i in range(100, len(df)):
                signal = SignalGenerator(model).generate_signal(
                    df.iloc[max(0, i-60):i+1],
                    df['Close'].iloc[i]
                )
                if signal and signal['signal']:
                    signals.append({
                        'timestamp': df.index[i],
                        'action': 'BUY' if signal['signal'] == 'BUY' else 'SELL',
                        'quantity': 1
                    })
            
            # Run backtest
            bt = Backtester(initial_capital=10000)
            metrics = bt.run_backtest(df, signals)
            
            results.append({
                'risk': risk,
                'tp': tp,
                'win_rate': metrics['win_rate'],
                'total_pnl': metrics['total_pnl'],
                'sharpe': metrics['sharpe_ratio']
            })
    
    # Print best results
    print("\n" + "="*60)
    print("OPTIMIZATION RESULTS")
    print("="*60)
    
    best = max(results, key=lambda x: x['sharpe'])
    print(f"Best Configuration (by Sharpe Ratio):")
    print(f"  Risk: {best['risk']*100:.0f}%")
    print(f"  Take Profit: {best['tp']*100:.0f}%")
    print(f"  Win Rate: {best['win_rate']:.1f}%")
    print(f"  P&L: ${best['total_pnl']:.2f}")
    print(f"  Sharpe Ratio: {best['sharpe']:.2f}")
    print("="*60)


# ============================================================================
# EXAMPLE 6: Multi-Symbol Portfolio Trading
# ============================================================================

def example_multi_symbol_trading():
    """
    Trade multiple symbols simultaneously
    Diversify risk across different assets
    """
    from options_scalping_bot import OptionsTradingBot, Config, PositionManager
    import threading
    
    symbols = ['SPY', 'QQQ', 'IWM']  # SPY, QQQ, Russell 2000
    
    # Shared position manager and capital
    position_manager = PositionManager(initial_capital=30000)
    
    def trade_symbol(symbol):
        Config.SYMBOL = symbol
        Config.INITIAL_CAPITAL = 10000  # $10k per symbol
        
        bot = OptionsTradingBot()
        bot.position_manager = position_manager  # Share positions
        bot.run(duration_minutes=60)
    
    # Run trading for each symbol in parallel threads
    threads = []
    for symbol in symbols:
        t = threading.Thread(target=trade_symbol, args=(symbol,))
        t.start()
        threads.append(t)
    
    # Wait for all to complete
    for t in threads:
        t.join()
    
    print("Multi-symbol trading complete!")


# ============================================================================
# EXAMPLE 7: Monitor and Alert System
# ============================================================================

def example_monitoring_alerts():
    """
    Set up alerts for trading events
    Get notified of important trades/drawdowns
    """
    import smtplib
    from email.mime.text import MIMEText
    
    class AlertSystem:
        def __init__(self, email: str, password: str):
            self.email = email
            self.password = password
        
        def send_alert(self, subject: str, message: str):
            """Send email alert"""
            try:
                msg = MIMEText(message)
                msg['Subject'] = f"[Trading Bot Alert] {subject}"
                msg['From'] = self.email
                msg['To'] = self.email
                
                # Use Gmail SMTP
                with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
                    server.login(self.email, self.password)
                    server.send_message(msg)
                
                print(f"✓ Alert sent: {subject}")
            except Exception as e:
                print(f"✗ Failed to send alert: {str(e)}")
    
    # Usage
    alerts = AlertSystem(
        email='your_email@gmail.com',
        password='your_app_password'
    )
    
    # Send alerts for important events
    alerts.send_alert(
        "Large Win",
        "Trade closed with +$500 profit on SPY call"
    )
    
    alerts.send_alert(
        "Drawdown Alert",
        "Portfolio drawdown exceeded 10% - review strategy"
    )


# ============================================================================
# EXAMPLE 8: Running Everything Together
# ============================================================================

def main():
    """
    Complete workflow:
    1. Backtest strategy
    2. Paper trade
    3. Live trade (with confirmation)
    """
    
    print("\n" + "="*60)
    print("OPTIONS SCALPING BOT - COMPLETE WORKFLOW")
    print("="*60)
    
    # Step 1: Backtest
    print("\n[Step 1] Backtesting strategy...")
    print("This shows how the strategy would have performed historically")
    # example_backtest_strategy()  # Uncomment to run
    
    # Step 2: Paper trade
    print("\n[Step 2] Paper trading...")
    print("This tests the live system with simulated money")
    # example_paper_trading()  # Uncomment to run
    
    # Step 3: Live trade
    print("\n[Step 3] Ready for live trading?")
    print("Only proceed if:")
    print("  ✓ Backtest results are profitable")
    print("  ✓ Paper trading win rate > 50%")
    print("  ✓ You understand the risks")
    print("  ✓ You have emergency kill switch ready")
    
    # confirmation = input("Start live trading? (yes/no): ")
    # if confirmation.lower() == 'yes':
    #     example_live_trading()


# ============================================================================
# RUNNING THE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    """
    To run each example, uncomment the function call below:
    """
    
    # EXAMPLE 1: Paper trading
    # example_paper_trading()
    
    # EXAMPLE 2: Backtesting
    example_backtest_strategy()
    
    # EXAMPLE 3: Train ML model
    # example_train_custom_model()
    
    # EXAMPLE 4: Live trading (CAREFUL - REAL MONEY!)
    # example_live_trading()
    
    # EXAMPLE 5: Parameter optimization
    # example_parameter_optimization()
    
    # EXAMPLE 6: Multi-symbol trading
    # example_multi_symbol_trading()
    
    # EXAMPLE 7: Monitoring alerts
    # example_monitoring_alerts()
    
    # EXAMPLE 8: Complete workflow
    # main()
    
    print("\n✓ Examples ready to run!")
    print("Uncomment the example you want to execute in the 'if __name__' section")
