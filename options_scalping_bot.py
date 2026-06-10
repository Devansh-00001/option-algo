"""
Options Scalping Trading Bot with Machine Learning Prediction
Real-time trading bot for options with ML-based price prediction
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# ML & Data Processing
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
import pickle

# Data & API
import yfinance as yf
import requests
from requests.auth import HTTPBasicAuth
import threading
import time

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Trading bot configuration"""
    # API Keys (replace with your actual credentials)
    ALPACA_API_KEY = os.getenv('ALPACA_API_KEY', 'YOUR_API_KEY')
    ALPACA_SECRET_KEY = os.getenv('ALPACA_SECRET_KEY', 'YOUR_SECRET_KEY')
    ALPACA_BASE_URL = 'https://api.example.com'  # Paper trading URL
    
    # Trading Parameters
    SYMBOL = 'SPY'  # Underlying asset
    OPTION_TYPE = 'call'  # 'call' or 'put'
    INITIAL_CAPITAL = 10000
    RISK_PER_TRADE = 0.02  # 2% risk per trade
    MAX_POSITION_SIZE = 5  # contracts
    STOP_LOSS_PERCENT = 0.05  # 5% stop loss
    TAKE_PROFIT_PERCENT = 0.10  # 10% take profit
    
    # ML Model Parameters
    MODEL_TYPE = 'gradient_boosting'  # 'random_forest' or 'gradient_boosting'
    LOOKBACK_PERIOD = 60  # minutes
    PREDICTION_HORIZON = 5  # minutes ahead
    MIN_DATA_POINTS = 100
    
    # Market Hours
    MARKET_OPEN = 9.5  # 9:30 AM
    MARKET_CLOSE = 16.0  # 4:00 PM
    
    # Logging
    LOG_LEVEL = logging.INFO


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logger(name: str) -> logging.Logger:
    """Setup logger configuration"""
    logger = logging.getLogger(name)
    logger.setLevel(Config.LOG_LEVEL)
    
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

logger = setup_logger('OptionsBot')


# ============================================================================
# ML MODEL MANAGER
# ============================================================================

class MLModel:
    """Machine Learning Model for price prediction"""
    
    def __init__(self, model_type: str = 'gradient_boosting'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.logger = setup_logger('MLModel')
        
    def create_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create features from OHLCV data
        Features: return, volatility, momentum, RSI, MACD, Bollinger Bands
        """
        features_list = []
        
        # Price-based features
        df['returns'] = df['Close'].pct_change()
        df['volatility'] = df['Close'].rolling(20).std()
        df['momentum'] = df['Close'].diff(10)
        
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        
        # Bollinger Bands
        bb_mid = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        df['bb_upper'] = bb_mid + (bb_std * 2)
        df['bb_lower'] = bb_mid - (bb_std * 2)
        df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Volume features
        df['volume_sma'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma']
        
        # Select features
        feature_cols = [
            'returns', 'volatility', 'momentum', 'rsi', 'macd', 
            'macd_signal', 'bb_position', 'volume_ratio'
        ]
        
        df = df.dropna()
        
        if len(df) < 2:
            return None, None
            
        X = df[feature_cols].values
        y = df['Close'].shift(-Config.PREDICTION_HORIZON).dropna()
        X = X[:len(y)]
        
        return X, y
    
    def train(self, df: pd.DataFrame) -> bool:
        """Train the ML model"""
        try:
            self.logger.info("Training ML model...")
            X, y = self.create_features(df)
            
            if X is None or len(X) < Config.MIN_DATA_POINTS:
                self.logger.warning(f"Insufficient data for training. Need {Config.MIN_DATA_POINTS}, got {len(X) if X is not None else 0}")
                return False
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train model
            if self.model_type == 'random_forest':
                self.model = RandomForestRegressor(
                    n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
                )
            else:  # gradient_boosting
                self.model = GradientBoostingRegressor(
                    n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
                )
            
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_score = self.model.score(X_train_scaled, y_train)
            test_score = self.model.score(X_test_scaled, y_test)
            
            self.logger.info(f"Model trained. Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
            self.is_trained = True
            return True
            
        except Exception as e:
            self.logger.error(f"Model training failed: {str(e)}")
            return False
    
    def predict(self, df: pd.DataFrame) -> Optional[float]:
        """Predict next price"""
        if not self.is_trained:
            return None
        
        try:
            X, _ = self.create_features(df)
            if X is None or len(X) == 0:
                return None
            
            X_scaled = self.scaler.transform(X[-1:])
            prediction = self.model.predict(X_scaled)[0]
            return prediction
        except Exception as e:
            self.logger.error(f"Prediction failed: {str(e)}")
            return None


# ============================================================================
# DATA HANDLER
# ============================================================================

class DataHandler:
    """Fetch and manage market data"""
    
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.logger = setup_logger('DataHandler')
        self.price_history = []
        self.lock = threading.Lock()
        
    def fetch_historical_data(self, period: str = '30d', interval: str = '1m') -> pd.DataFrame:
        """Fetch historical OHLCV data using yfinance"""
        try:
            self.logger.info(f"Fetching historical data for {self.symbol}...")
            df = yf.download(
                self.symbol,
                period=period,
                interval=interval,
                progress=False
            )
            
            if df is None or len(df) == 0:
                self.logger.warning("No data retrieved")
                return pd.DataFrame()
            
            self.logger.info(f"Retrieved {len(df)} data points")
            return df
        
        except Exception as e:
            self.logger.error(f"Data fetch error: {str(e)}")
            return pd.DataFrame()
    
    def get_live_price(self) -> Optional[float]:
        """Get current live price"""
        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period='1d')
            if len(data) > 0:
                return data['Close'].iloc[-1]
        except Exception as e:
            self.logger.error(f"Live price fetch error: {str(e)}")
        return None
    
    def add_price_update(self, price: float, volume: int):
        """Add price update to history"""
        with self.lock:
            self.price_history.append({
                'timestamp': datetime.now(),
                'price': price,
                'volume': volume
            })
            
            # Keep only last 1000 updates
            if len(self.price_history) > 1000:
                self.price_history = self.price_history[-1000:]


# ============================================================================
# POSITION & RISK MANAGER
# ============================================================================

class PositionManager:
    """Manage trading positions and risk"""
    
    def __init__(self, initial_capital: float):
        self.capital = initial_capital
        self.positions = []
        self.trades_history = []
        self.logger = setup_logger('PositionManager')
        self.lock = threading.Lock()
        
    def open_position(self, symbol: str, option_type: str, quantity: int, 
                     entry_price: float, stop_loss: float, take_profit: float) -> Dict:
        """Open a new position"""
        with self.lock:
            position = {
                'id': len(self.positions) + 1,
                'symbol': symbol,
                'type': option_type,
                'quantity': quantity,
                'entry_price': entry_price,
                'entry_time': datetime.now(),
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'status': 'open',
                'pnl': 0
            }
            
            position_cost = entry_price * quantity * 100  # 1 contract = 100 shares
            
            if position_cost > self.capital:
                self.logger.warning(f"Insufficient capital. Required: ${position_cost:.2f}, Available: ${self.capital:.2f}")
                return None
            
            self.capital -= position_cost
            self.positions.append(position)
            self.logger.info(f"Position opened: {symbol} {option_type} x{quantity} @ ${entry_price:.2f}")
            return position
    
    def close_position(self, position_id: int, exit_price: float) -> Optional[Dict]:
        """Close an open position"""
        with self.lock:
            for pos in self.positions:
                if pos['id'] == position_id and pos['status'] == 'open':
                    pnl = (exit_price - pos['entry_price']) * pos['quantity'] * 100
                    pnl_percent = (exit_price - pos['entry_price']) / pos['entry_price'] * 100
                    
                    pos['exit_price'] = exit_price
                    pos['exit_time'] = datetime.now()
                    pos['pnl'] = pnl
                    pos['pnl_percent'] = pnl_percent
                    pos['status'] = 'closed'
                    
                    self.capital += exit_price * pos['quantity'] * 100
                    self.trades_history.append(pos)
                    
                    self.logger.info(
                        f"Position closed: PnL ${pnl:.2f} ({pnl_percent:.2f}%)"
                    )
                    return pos
        
        return None
    
    def check_positions(self, current_price: float) -> List[Dict]:
        """Check positions for stop loss / take profit"""
        closed_positions = []
        
        with self.lock:
            for pos in self.positions:
                if pos['status'] == 'open':
                    if current_price <= pos['stop_loss']:
                        closed_pos = self.close_position(pos['id'], pos['stop_loss'])
                        if closed_pos:
                            closed_positions.append(('SL', closed_pos))
                    
                    elif current_price >= pos['take_profit']:
                        closed_pos = self.close_position(pos['id'], pos['take_profit'])
                        if closed_pos:
                            closed_positions.append(('TP', closed_pos))
        
        return closed_positions
    
    def get_portfolio_stats(self) -> Dict:
        """Get portfolio statistics"""
        with self.lock:
            total_pnl = sum(trade['pnl'] for trade in self.trades_history)
            open_positions_value = sum(
                pos['quantity'] * 100 * pos['entry_price'] 
                for pos in self.positions if pos['status'] == 'open'
            )
            
            return {
                'capital': self.capital,
                'total_pnl': total_pnl,
                'open_positions': len([p for p in self.positions if p['status'] == 'open']),
                'closed_trades': len(self.trades_history),
                'open_positions_value': open_positions_value,
                'win_rate': self._calculate_win_rate()
            }
    
    def _calculate_win_rate(self) -> float:
        """Calculate win rate from closed trades"""
        if not self.trades_history:
            return 0.0
        
        wins = sum(1 for t in self.trades_history if t['pnl'] > 0)
        return (wins / len(self.trades_history)) * 100


# ============================================================================
# SIGNAL GENERATOR
# ============================================================================

class SignalGenerator:
    """Generate trading signals based on ML predictions"""
    
    def __init__(self, ml_model: MLModel):
        self.ml_model = ml_model
        self.logger = setup_logger('SignalGenerator')
    
    def generate_signal(self, df: pd.DataFrame, current_price: float) -> Optional[Dict]:
        """Generate trading signal"""
        if not self.ml_model.is_trained:
            return None
        
        try:
            prediction = self.ml_model.predict(df)
            
            if prediction is None:
                return None
            
            price_change_percent = (prediction - current_price) / current_price * 100
            
            signal = None
            confidence = abs(price_change_percent) / 5.0  # Normalize confidence
            confidence = min(confidence, 1.0)  # Cap at 100%
            
            if price_change_percent > 1.0:  # Predicted up move > 1%
                signal = 'BUY'
            elif price_change_percent < -1.0:  # Predicted down move > 1%
                signal = 'SELL'
            
            return {
                'signal': signal,
                'predicted_price': prediction,
                'current_price': current_price,
                'price_change_percent': price_change_percent,
                'confidence': confidence,
                'timestamp': datetime.now()
            }
        
        except Exception as e:
            self.logger.error(f"Signal generation error: {str(e)}")
            return None


# ============================================================================
# MAIN TRADING BOT
# ============================================================================

class OptionsTradingBot:
    """Main trading bot orchestrator"""
    
    def __init__(self):
        self.logger = setup_logger('TradingBot')
        self.data_handler = DataHandler(Config.SYMBOL)
        self.ml_model = MLModel(Config.MODEL_TYPE)
        self.position_manager = PositionManager(Config.INITIAL_CAPITAL)
        self.signal_generator = SignalGenerator(self.ml_model)
        self.is_running = False
        
    def initialize(self) -> bool:
        """Initialize the bot"""
        self.logger.info("=" * 60)
        self.logger.info("OPTIONS SCALPING BOT - INITIALIZATION")
        self.logger.info("=" * 60)
        
        # Fetch and train on historical data
        df = self.data_handler.fetch_historical_data(period='60d', interval='1m')
        
        if df.empty:
            self.logger.error("Failed to fetch historical data")
            return False
        
        if not self.ml_model.train(df):
            self.logger.error("Failed to train ML model")
            return False
        
        self.logger.info("Bot initialized successfully")
        return True
    
    def check_market_hours(self) -> bool:
        """Check if market is currently open"""
        now = datetime.now()
        hour = now.hour + now.minute / 60
        
        # Check if weekday (0-4 = Mon-Fri)
        if now.weekday() >= 5:
            return False
        
        return Config.MARKET_OPEN <= hour < Config.MARKET_CLOSE
    
    def execute_trade(self, signal: Dict) -> Optional[Dict]:
        """Execute trade based on signal"""
        if signal is None or signal['signal'] is None:
            return None
        
        current_price = signal['current_price']
        confidence = signal['confidence']
        
        # Only trade if confidence > 50%
        if confidence < 0.5:
            return None
        
        # Calculate position size based on confidence
        base_quantity = int(Config.MAX_POSITION_SIZE * confidence)
        if base_quantity == 0:
            base_quantity = 1
        
        # Calculate stop loss and take profit
        if signal['signal'] == 'BUY':
            stop_loss = current_price * (1 - Config.STOP_LOSS_PERCENT)
            take_profit = current_price * (1 + Config.TAKE_PROFIT_PERCENT)
        else:  # SELL
            stop_loss = current_price * (1 + Config.STOP_LOSS_PERCENT)
            take_profit = current_price * (1 - Config.TAKE_PROFIT_PERCENT)
        
        position = self.position_manager.open_position(
            symbol=Config.SYMBOL,
            option_type=signal['signal'].lower(),
            quantity=base_quantity,
            entry_price=current_price,
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        return position
    
    def run(self, duration_minutes: int = 60):
        """Run the trading bot"""
        if not self.initialize():
            self.logger.error("Failed to initialize bot")
            return
        
        self.is_running = True
        start_time = datetime.now()
        iterations = 0
        
        self.logger.info(f"Starting trading for {duration_minutes} minutes...")
        self.logger.info("=" * 60)
        
        try:
            while self.is_running:
                if datetime.now() - start_time > timedelta(minutes=duration_minutes):
                    break
                
                if not self.check_market_hours():
                    self.logger.info("Market is closed. Waiting...")
                    time.sleep(60)
                    continue
                
                iterations += 1
                
                # Get latest data
                df = self.data_handler.fetch_historical_data(period='7d', interval='1m')
                if df.empty:
                    self.logger.warning("No data available")
                    time.sleep(10)
                    continue
                
                current_price = self.data_handler.get_live_price()
                if current_price is None:
                    time.sleep(10)
                    continue
                
                # Check existing positions for SL/TP
                closed_positions = self.position_manager.check_positions(current_price)
                for reason, pos in closed_positions:
                    self.logger.info(f"Position closed by {reason}: {pos['symbol']}")
                
                # Generate signal
                signal = self.signal_generator.generate_signal(df, current_price)
                
                if signal and signal['signal']:
                    self.logger.info(
                        f"Signal: {signal['signal']} | Price: ${current_price:.2f} | "
                        f"Predicted: ${signal['predicted_price']:.2f} | "
                        f"Confidence: {signal['confidence']*100:.1f}%"
                    )
                    
                    # Execute trade
                    position = self.execute_trade(signal)
                
                # Log stats every 10 iterations
                if iterations % 10 == 0:
                    stats = self.position_manager.get_portfolio_stats()
                    self.logger.info(
                        f"Portfolio: Capital=${stats['capital']:.2f}, "
                        f"PnL=${stats['total_pnl']:.2f}, "
                        f"Open={stats['open_positions']}, "
                        f"Closed={stats['closed_trades']}, "
                        f"Win Rate={stats['win_rate']:.1f}%"
                    )
                
                # Wait before next iteration
                time.sleep(30)  # Check every 30 seconds
        
        except KeyboardInterrupt:
            self.logger.info("Bot stopped by user")
        except Exception as e:
            self.logger.error(f"Bot error: {str(e)}")
        finally:
            self.stop()
    
    def stop(self):
        """Stop the bot and close positions"""
        self.is_running = False
        
        self.logger.info("=" * 60)
        self.logger.info("STOPPING BOT - FINAL STATS")
        self.logger.info("=" * 60)
        
        # Close all open positions at market price
        current_price = self.data_handler.get_live_price()
        if current_price:
            for pos in self.position_manager.positions:
                if pos['status'] == 'open':
                    self.position_manager.close_position(pos['id'], current_price)
        
        # Final stats
        stats = self.position_manager.get_portfolio_stats()
        
        self.logger.info(f"Final Capital: ${stats['capital']:.2f}")
        self.logger.info(f"Total P&L: ${stats['total_pnl']:.2f}")
        self.logger.info(f"Closed Trades: {stats['closed_trades']}")
        self.logger.info(f"Win Rate: {stats['win_rate']:.1f}%")
        self.logger.info(f"Open Positions: {stats['open_positions']}")
        
        # Save trade history
        self._save_results()
    
    def _save_results(self):
        """Save trading results to file"""
        results = {
            'timestamp': datetime.now().isoformat(),
            'symbol': Config.SYMBOL,
            'initial_capital': Config.INITIAL_CAPITAL,
            'final_capital': self.position_manager.capital,
            'total_pnl': sum(t['pnl'] for t in self.position_manager.trades_history),
            'trades': [
                {
                    'entry_price': t['entry_price'],
                    'exit_price': t['exit_price'],
                    'quantity': t['quantity'],
                    'pnl': t['pnl'],
                    'pnl_percent': t['pnl_percent'],
                    'duration': str(t['exit_time'] - t['entry_time'])
                }
                for t in self.position_manager.trades_history
            ]
        }
        
        with open('/mnt/user-data/outputs/bot_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info("Results saved to bot_results.json")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    bot = OptionsTradingBot()
    
    # Run the bot for 60 minutes (demo mode)
    # For live trading, increase duration or remove the limit
    bot.run(duration_minutes=60)
