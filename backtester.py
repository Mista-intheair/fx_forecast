"""
Backtesting Engine for Strategy Validation
"""

import numpy as np
import pandas as pd
from config import BACKTEST_CONFIG


class Backtester:
    """
    回測引擎
    
    用於驗證預測模型在真實交易中的表現
    """
    
    def __init__(self, initial_capital=None):
        if initial_capital is None:
            initial_capital = BACKTEST_CONFIG['initial_capital']
        
        self.initial_capital = initial_capital
        self.portfolio_value = [initial_capital]
        self.positions = []
        self.trades = []
        self.cash = initial_capital
        
    def run(self, dates, prices, signals):
        """
        運行回測
        
        參數:
            dates: 交易日期序列
            prices: 價格序列
            signals: 交易信號 (1=買入, -1=賣出, 0=持倉)
        """
        
        if len(dates) != len(prices) or len(dates) != len(signals):
            raise ValueError("dates、prices 和 signals 長度必須相同")
        
        position = 0  # 當前頭寸 (1=多頭, -1=空頭, 0=無頭寸)
        position_price = 0  # 建倉價格
        
        for i in range(len(dates)):
            date = dates[i]
            price = prices[i]
            signal = signals[i]
            
            # 處理信號
            if signal != 0 and position == 0:
                # 開倉
                position_size = self.initial_capital * BACKTEST_CONFIG['position_size'] / price
                self.cash -= position_size * price * (1 + BACKTEST_CONFIG['transaction_cost'])
                position = signal
                position_price = price
                
                self.trades.append({
                    'date': date,
                    'type': '開倉',
                    'signal': signal,
                    'price': price,
                    'size': position_size
                })
                
            elif signal != 0 and position != 0:
                # 平倉並反向開倉
                pnl = (price - position_price) * position_size * position
                self.cash += position_size * price * (1 - BACKTEST_CONFIG['transaction_cost']) + pnl
                
                self.trades.append({
                    'date': date,
                    'type': '平倉',
                    'price': price,
                    'size': position_size,
                    'pnl': pnl
                })
                
                # 反向開倉
                position_size = self.cash * BACKTEST_CONFIG['position_size'] / price
                self.cash -= position_size * price * (1 + BACKTEST_CONFIG['transaction_cost'])
                position = signal
                position_price = price
                
                self.trades.append({
                    'date': date,
                    'type': '開倉',
                    'signal': signal,
                    'price': price,
                    'size': position_size
                })
            
            # 計算投資組合價值
            if position != 0:
                position_value = position_size * price * position
                portfolio_value = self.cash + position_value
            else:
                portfolio_value = self.cash
            
            self.portfolio_value.append(portfolio_value)
            self.positions.append(position)
        
        return self._calculate_metrics()
    
    def _calculate_metrics(self):
        """計算回測指標"""
        portfolio_values = np.array(self.portfolio_value)
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # 基本指標
        total_return = (portfolio_values[-1] - self.initial_capital) / self.initial_capital
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        
        # Sharpe 比率（假設無風險利率 2%）
        excess_return = returns - 0.02 / 252
        sharpe_ratio = np.mean(excess_return) / np.std(excess_return) * np.sqrt(252) if np.std(excess_return) > 0 else 0
        
        # 最大回撤
        cumulative = (1 + returns).cumprod()
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        # 勝率
        if self.trades:
            winning_trades = sum(1 for trade in self.trades if trade.get('pnl', 0) > 0)
            total_closed_trades = sum(1 for trade in self.trades if trade['type'] == '平倉')
            win_rate = winning_trades / total_closed_trades if total_closed_trades > 0 else 0
        else:
            win_rate = 0
        
        metrics = {
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'num_trades': len([t for t in self.trades if t['type'] == '開倉']),
            'final_portfolio_value': portfolio_values[-1]
        }
        
        return metrics
    
    def get_results_dataframe(self):
        """獲取回測結果 DataFrame"""
        trades_df = pd.DataFrame(self.trades)
        return trades_df
    
    def summary(self, metrics):
        """打印回測摘要"""
        print("\n" + "="*60)
        print("回測結果摘要")
        print("="*60)
        print(f"初始資本: ${self.initial_capital:,.2f}")
        print(f"最終投資組合價值: ${metrics['final_portfolio_value']:,.2f}")
        print(f"總收益率: {metrics['total_return']:.2%}")
        print(f"年化收益率: {metrics['annual_return']:.2%}")
        print(f"Sharpe 比率: {metrics['sharpe_ratio']:.4f}")
        print(f"最大回撤: {metrics['max_drawdown']:.2%}")
        print(f"勝率: {metrics['win_rate']:.2%}")
        print(f"交易次數: {metrics['num_trades']}")
        print("="*60)
