"""
Visualization Tools for Model Analysis and Results
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from datetime import datetime
import os


class Visualizer:
    """數據可視化工具"""
    
    def __init__(self, results_dir='./results'):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        sns.set_style("whitegrid")
        
    def plot_time_series(self, dates, prices, predictions=None, signals=None):
        """繪製時間序列圖"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(dates, prices, 'b-', label='實際價格', linewidth=2)
        
        if predictions is not None:
            ax.plot(dates, predictions, 'r--', label='預測值', alpha=0.7, linewidth=1.5)
        
        if signals is not None:
            buy_signals = signals == 1
            sell_signals = signals == -1
            ax.scatter(dates[buy_signals], prices[buy_signals], marker='^', 
                      color='green', label='買入信號', s=100, zorder=5)
            ax.scatter(dates[sell_signals], prices[sell_signals], marker='v', 
                      color='red', label='賣出信號', s=100, zorder=5)
        
        ax.set_xlabel('日期')
        ax.set_ylabel('USD/TWD 匯率')
        ax.set_title('USD/TWD 匯率預測與交易信號')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filepath = os.path.join(self.results_dir, 'timeseries_forecast.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"時間序列圖已保存: {filepath}")
        plt.close()
        
    def plot_portfolio_performance(self, portfolio_values, dates=None):
        """繪製投資組合績效"""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        if dates is not None:
            ax.plot(dates, portfolio_values[1:], 'b-', linewidth=2)
            ax.set_xlabel('日期')
        else:
            ax.plot(portfolio_values, 'b-', linewidth=2)
            ax.set_xlabel('交易日')
        
        ax.set_ylabel('投資組合價值 ($)')
        ax.set_title('投資組合績效')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        filepath = os.path.join(self.results_dir, 'portfolio_performance.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"投資組合績效圖已保存: {filepath}")
        plt.close()
        
    def plot_feature_importance(self, importance_df, title='特徵重要性'):
        """繪製特徵重要性"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 確定要使用的列名
        if 'importance' in importance_df.columns:
            col_name = 'importance'
        elif 'abs_weight' in importance_df.columns:
            col_name = 'abs_weight'
        elif 'weight' in importance_df.columns:
            col_name = 'weight'
        else:
            print(f"警告：無法識別重要性列，可用列為: {importance_df.columns.tolist()}")
            return
        
        importance_df = importance_df.sort_values(col_name, ascending=True)
        ax.barh(range(len(importance_df)), importance_df[col_name].values)
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'].values)
        ax.set_xlabel('重要性')
        ax.set_title(title)
        plt.tight_layout()
        
        filepath = os.path.join(self.results_dir, 'feature_importance.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"特徵重要性圖已保存: {filepath}")
        plt.close()
        
    def plot_residuals_distribution(self, residuals):
        """繪製殘差分佈"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 直方圖
        ax1.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        ax1.set_xlabel('殘差')
        ax1.set_ylabel('頻數')
        ax1.set_title('殘差分佈')
        ax1.grid(True, alpha=0.3)
        
        # Q-Q 圖
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=ax2)
        ax2.set_title('Q-Q 圖')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filepath = os.path.join(self.results_dir, 'residuals_analysis.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"殘差分析圖已保存: {filepath}")
        plt.close()
        
    def plot_prediction_vs_actual(self, y_actual, y_pred):
        """繪製預測 vs 實際"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 散點圖
        ax1.scatter(y_actual, y_pred, alpha=0.5)
        min_val = min(y_actual.min(), y_pred.min())
        max_val = max(y_actual.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        ax1.set_xlabel('實際值')
        ax1.set_ylabel('預測值')
        ax1.set_title('預測 vs 實際 (散點圖)')
        ax1.grid(True, alpha=0.3)
        
        # 時間序列
        ax2.plot(y_actual.values, label='實際值', alpha=0.7)
        ax2.plot(y_pred, label='預測值', alpha=0.7)
        ax2.set_xlabel('樣本')
        ax2.set_ylabel('匯率變化')
        ax2.set_title('預測 vs 實際 (時間序列)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filepath = os.path.join(self.results_dir, 'prediction_vs_actual.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"預測對比圖已保存: {filepath}")
        plt.close()
    
    def create_summary_report(self, metrics, feature_weights, importance_gb):
        """創建綜合報告"""
        
        fig = plt.figure(figsize=(14, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # 績效指標表
        ax1 = fig.add_subplot(gs[0, :])
        ax1.axis('tight')
        ax1.axis('off')
        
        metrics_data = [
            ['指標', '數值'],
            ['總收益率', f"{metrics['total_return']:.2%}"],
            ['年化收益率', f"{metrics['annual_return']:.2%}"],
            ['Sharpe 比率', f"{metrics['sharpe_ratio']:.4f}"],
            ['最大回撤', f"{metrics['max_drawdown']:.2%}"],
            ['勝率', f"{metrics['win_rate']:.2%}"],
        ]
        
        table1 = ax1.table(cellText=metrics_data, cellLoc='center', loc='center',
                          colWidths=[0.5, 0.5])
        table1.auto_set_font_size(False)
        table1.set_fontsize(10)
        table1.scale(1, 2)
        ax1.set_title('模型績效指標', fontsize=12, fontweight='bold', pad=20)
        
        # 基線模型特徵權重
        ax2 = fig.add_subplot(gs[1, 0])
        top_features = feature_weights.head(5).sort_values('weight')
        ax2.barh(range(len(top_features)), top_features['weight'].values)
        ax2.set_yticks(range(len(top_features)))
        ax2.set_yticklabels(top_features['feature'].values)
        ax2.set_xlabel('權重')
        ax2.set_title('Elastic Net 特徵權重', fontweight='bold')
        
        # 梯度提升機特徵重要性
        ax3 = fig.add_subplot(gs[1, 1])
        top_importance = importance_gb.head(5).sort_values('importance')
        ax3.barh(range(len(top_importance)), top_importance['importance'].values, color='orange')
        ax3.set_yticks(range(len(top_importance)))
        ax3.set_yticklabels(top_importance['feature'].values)
        ax3.set_xlabel('重要性')
        ax3.set_title('XGBoost 特徵重要性', fontweight='bold')
        
        # 說明文字
        ax4 = fig.add_subplot(gs[2, :])
        ax4.axis('off')
        
        explanation = """
模型架構：
• 層次 1 (基線)：Elastic Net 捕捉線性關係
• 層次 2 (非線性)：XGBoost 捕捉特徵交互
• 層次 3 (制度)：HMM 識別市場狀態轉換

集成預測 = 基線預測 + XGBoost預測 + HMM動態調整
        """
        
        ax4.text(0.5, 0.5, explanation, transform=ax4.transAxes,
                fontsize=10, verticalalignment='center', horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                family='monospace')
        
        plt.savefig(os.path.join(self.results_dir, 'summary_report.png'), 
                   dpi=300, bbox_inches='tight')
        print(f"綜合報告已保存: {os.path.join(self.results_dir, 'summary_report.png')}")
        plt.close()
