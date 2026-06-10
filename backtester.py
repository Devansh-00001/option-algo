"""
BACKTESTING MODULE - Test trading strategy on historical data
Analyze performance, metrics, and optimize parameters before live trading
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger('BacktesterLogger')


class Backtester:
    """Backtest trading strategy on historical OHLCV data"""
    
    def __init__(self, initial_capital: float = 10000):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.trades = []
        self.portfolio_values = [initial_capital]
        self.portfolio_dates = []
        self.logger = logging.getLogger('Backtester')
        
    def run_backtest(self, df: pd.DataFrame, signals: List[Dict]) -> Dict:
        """
        Run backtest on historical data with given signals
        
        Args:
            df: OHLCV dataframe with timestamp index
            signals: List of signal dicts with timestamp, signal type, entry/exit
        
        Returns:
            Performance metrics dictionary
        """
        
        if df.empty or not signals:
            return self._empty_results()
        
        # Sort signals by timestamp
        signals = sorted(signals, key=lambda x: x['timestamp'])
        
        open_position = None
        signal_idx = 0
        
        for idx, row in df.iterrows():
            current_price = row['Close']
            current_time = idx
            
            # Check for signal at this time
            if signal_idx < len(signals):
                signal = signals[signal_idx]
                
                if current_time >= signal['timestamp']:
                    if signal['action'] == 'BUY' and open_position is None:
                        open_position = {
                            'entry_price': current_price,
                            'entry_time': current_time,
                            'quantity': signal.get('quantity', 1),
                            'type': 'CALL'
                        }
                    
                    elif signal['action'] == 'SELL' and open_position is not None:
                        pnl = (current_price - open_position['entry_price']) * open_position['quantity'] * 100
                        trade = {
                            'entry_price': open_position['entry_price'],
                            'exit_price': current_price,
                            'entry_time': open_position['entry_time'],
                            'exit_time': current_time,
                            'quantity': open_position['quantity'],
                            'pnl': pnl,
                            'pnl_percent': (current_price - open_position['entry_price']) / open_position['entry_price'] * 100
                        }
                        self.trades.append(trade)
                        self.capital += pnl
                        open_position = None
                    
                    signal_idx += 1
            
            # Check for stop loss / take profit
            if open_position:
                price_change = (current_price - open_position['entry_price']) / open_position['entry_price']
                
                if price_change <= -0.05:  # 5% stop loss
                    pnl = (current_price - open_position['entry_price']) * open_position['quantity'] * 100
                    trade = {
                        'entry_price': open_position['entry_price'],
                        'exit_price': current_price,
                        'entry_time': open_position['entry_time'],
                        'exit_time': current_time,
                        'quantity': open_position['quantity'],
                        'pnl': pnl,
                        'pnl_percent': price_change * 100,
                        'exit_reason': 'Stop Loss'
                    }
                    self.trades.append(trade)
                    self.capital += pnl
                    open_position = None
                
                elif price_change >= 0.10:  # 10% take profit
                    pnl = (current_price - open_position['entry_price']) * open_position['quantity'] * 100
                    trade = {
                        'entry_price': open_position['entry_price'],
                        'exit_price': current_price,
                        'entry_time': open_position['entry_time'],
                        'exit_time': current_time,
                        'quantity': open_position['quantity'],
                        'pnl': pnl,
                        'pnl_percent': price_change * 100,
                        'exit_reason': 'Take Profit'
                    }
                    self.trades.append(trade)
                    self.capital += pnl
                    open_position = None
            
            self.portfolio_values.append(self.capital)
            self.portfolio_dates.append(current_time)
        
        return self._calculate_metrics()
    
    def _empty_results(self) -> Dict:
        """Return empty results"""
        return {
            'total_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0,
            'total_pnl': 0,
            'total_return_percent': 0,
            'avg_trade_pnl': 0,
            'max_profit': 0,
            'max_loss': 0,
            'profit_factor': 0,
            'sharpe_ratio': 0,
            'max_drawdown': 0,
            'recovery_factor': 0
        }
    
    def _calculate_metrics(self) -> Dict:
        """Calculate performance metrics"""
        
        if not self.trades:
            return self._empty_results()
        
        trades_df = pd.DataFrame(self.trades)
        
        # Basic metrics
        total_trades = len(self.trades)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = len(trades_df[trades_df['pnl'] <= 0])
        
        total_pnl = trades_df['pnl'].sum()
        total_return_percent = (total_pnl / self.initial_capital) * 100
        
        # P&L metrics
        winning_pnl = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
        losing_pnl = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
        
        profit_factor = winning_pnl / losing_pnl if losing_pnl > 0 else 0
        max_profit = trades_df['pnl'].max()
        max_loss = trades_df['pnl'].min()
        avg_trade_pnl = trades_df['pnl'].mean()
        
        # Risk metrics
        portfolio_returns = pd.Series(self.portfolio_values).pct_change().dropna()
        sharpe_ratio = self._calculate_sharpe_ratio(portfolio_returns)
        max_drawdown = self._calculate_max_drawdown()
        
        # Recovery factor
        recovery_factor = total_pnl / abs(max_loss) if max_loss < 0 else 0
        
        return {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': (winning_trades / total_trades * 100) if total_trades > 0 else 0,
            'total_pnl': round(total_pnl, 2),
            'total_return_percent': round(total_return_percent, 2),
            'avg_trade_pnl': round(avg_trade_pnl, 2),
            'max_profit': round(max_profit, 2),
            'max_loss': round(max_loss, 2),
            'profit_factor': round(profit_factor, 2),
            'sharpe_ratio': round(sharpe_ratio, 2),
            'max_drawdown': round(max_drawdown * 100, 2),
            'recovery_factor': round(recovery_factor, 2),
            'trades': self.trades
        }
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio"""
        if len(returns) < 2:
            return 0
        
        excess_returns = returns - (risk_free_rate / 252)
        return np.sqrt(252) * (excess_returns.mean() / excess_returns.std())
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown"""
        if not self.portfolio_values:
            return 0
        
        portfolio = np.array(self.portfolio_values)
        running_max = np.maximum.accumulate(portfolio)
        drawdown = (portfolio - running_max) / running_max
        return drawdown.min()
    
    def plot_results(self, save_path: str = '/mnt/user-data/outputs/backtest_results.png'):
        """Plot backtest results"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Portfolio value over time
            axes[0, 0].plot(self.portfolio_dates, self.portfolio_values, linewidth=2)
            axes[0, 0].set_title('Portfolio Value Over Time')
            axes[0, 0].set_xlabel('Date')
            axes[0, 0].set_ylabel('Value ($)')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Trade PnL distribution
            if self.trades:
                pnl_values = [t['pnl'] for t in self.trades]
                axes[0, 1].hist(pnl_values, bins=30, edgecolor='black', alpha=0.7)
                axes[0, 1].set_title('Trade P&L Distribution')
                axes[0, 1].set_xlabel('P&L ($)')
                axes[0, 1].set_ylabel('Frequency')
                axes[0, 1].grid(True, alpha=0.3)
            
            # Win rate
            if self.trades:
                winning = len([t for t in self.trades if t['pnl'] > 0])
                losing = len(self.trades) - winning
                axes[1, 0].bar(['Wins', 'Losses'], [winning, losing], color=['green', 'red'], alpha=0.7)
                axes[1, 0].set_title(f"Win Rate: {winning/len(self.trades)*100:.1f}%")
                axes[1, 0].grid(True, alpha=0.3, axis='y')
            
            # Drawdown
            if self.portfolio_values:
                portfolio = np.array(self.portfolio_values)
                running_max = np.maximum.accumulate(portfolio)
                drawdown = (portfolio - running_max) / running_max * 100
                axes[1, 1].fill_between(range(len(drawdown)), drawdown, 0, color='red', alpha=0.5)
                axes[1, 1].set_title('Drawdown Over Time')
                axes[1, 1].set_xlabel('Trade Number')
                axes[1, 1].set_ylabel('Drawdown (%)')
                axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Chart saved to {save_path}")
            
        except Exception as e:
            print(f"Failed to plot results: {str(e)}")
    
    def export_results(self, filepath: str = '/mnt/user-data/outputs/backtest_results.json'):
        """Export results to JSON"""
        metrics = self._calculate_metrics()
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'initial_capital': self.initial_capital,
            'final_capital': self.capital,
            'metrics': {k: v for k, v in metrics.items() if k != 'trades'},
            'trades': metrics.get('trades', [])
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results exported to {filepath}")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def example_backtest():
    """Example backtesting workflow"""
    
    import yfinance as yf
    from datetime import datetime, timedelta
    
    # Download historical data
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    df = yf.download('SPY', start=start_date, end=end_date, interval='1m')
    
    # Generate sample signals (in real use, come from ML model)
    signals = []
    for i in range(0, len(df), 50):  # Signal every 50 bars
        if i < len(df):
            signals.append({
                'timestamp': df.index[i],
                'action': 'BUY' if i % 100 == 0 else 'SELL',
                'quantity': 1
            })
    
    # Run backtest
    bt = Backtester(initial_capital=10000)
    metrics = bt.run_backtest(df, signals)
    
    # Print results
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)
    print(f"Total Trades: {metrics['total_trades']}")
    print(f"Win Rate: {metrics['win_rate']:.1f}%")
    print(f"Total P&L: ${metrics['total_pnl']:.2f}")
    print(f"Total Return: {metrics['total_return_percent']:.2f}%")
    print(f"Max Profit: ${metrics['max_profit']:.2f}")
    print(f"Max Loss: ${metrics['max_loss']:.2f}")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2f}%")
    print("="*60)
    
    # Export and plot
    bt.export_results()
    bt.plot_results()


if __name__ == "__main__":
    example_backtest()
