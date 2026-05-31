"""
USD/TWD Exchange Rate Forecast System - Main Entry Point

運行此腳本來執行完整的預測流程：
1. 下載和准備數據
2. 訓練集成模型
3. 生成預測和交易信號
4. 執行回測
5. 生成可視化報告
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime

# 添加項目路徑
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_manager import DataManager
from models.ensemble_model import EnsembleModel
from backtester import Backtester
from visualizer import Visualizer


def main():
    """主函數"""
    
    print("\n" + "="*70)
    print("美元/台幣匯率預測系統")
    print("="*70)
    
    # ========== 步驟 1：數據準備 ==========
    print("\n[步驟 1] 數據準備")
    print("-" * 70)
    
    dm = DataManager()
    
    # 嘗試加載已有數據，如果沒有則下載
    try:
        if not dm.load_features('data/features.csv'):
            print("開始下載數據...")
            if not dm.download_price_data():
                print("❌ 數據下載失敗，終止")
                return False
            
            if not dm.generate_features():
                print("❌ 特徵生成失敗，終止")
                return False
            
            dm.save_features()
    except Exception as e:
        print(f"⚠ 數據準備出錯: {e}")
        print("嘗試下載新數據...")
        
        if not dm.download_price_data():
            print("❌ 數據下載失敗")
            return False
        
        if not dm.generate_features():
            print("❌ 特徵生成失敗")
            return False
        
        dm.save_features()
    
    # 驗證特徵數據不為空
    if dm.features is None or dm.features.empty:
        print("❌ 特徵數據為空，無法繼續")
        return False
    
    X, y = dm.get_features_for_modeling()
    print(f"✓ 特徵維度: {X.shape}")
    print(f"  - 樣本數: {len(X)}")
    print(f"  - 特徵數: {X.shape[1]}")
    
    # ========== 步驟 2：模型訓練 ==========
    print("\n[步驟 2] 模型訓練")
    print("-" * 70)
    
    ensemble = EnsembleModel()
    ensemble.train(X, y)
    
    # ========== 步驟 3：模型評估 ==========
    print("\n[步驟 3] 模型評估")
    print("-" * 70)
    
    # 在全部數據上評估（用於演示）
    eval_metrics = ensemble.evaluate(X, y)
    print(f"✓ 評估指標:")
    print(f"  - R² 得分: {eval_metrics['r2']:.4f}")
    print(f"  - RMSE: {eval_metrics['rmse']:.6f}")
    print(f"  - MAE: {eval_metrics['mae']:.6f}")
    
    # ========== 步驟 4：預測和信號生成 ==========
    print("\n[步驟 4] 預測和信號生成")
    print("-" * 70)
    
    predictions = ensemble.predict(X, return_components=False)
    signals = ensemble.generate_signal(predictions)
    
    print(f"✓ 生成 {len(predictions)} 個預測值")
    print(f"✓ 買入信號: {np.sum(signals == 1)}")
    print(f"✓ 賣出信號: {np.sum(signals == -1)}")
    print(f"✓ 無信號: {np.sum(signals == 0)}")
    
    # ========== 步驟 5：回測 ==========
    print("\n[步驟 5] 策略回測")
    print("-" * 70)
    
    backtester = Backtester()
    
    # 獲取價格序列
    prices = dm.features['usd_twd'].values
    dates = dm.features.index
    
    # 確保數據對齐：predictions 和 signals 應該與 features 長度相同
    # 如果 X 和 features 長度不同，需要調整
    print(f"  調試信息:")
    print(f"    - X 長度: {len(X)}")
    print(f"    - 預測長度: {len(predictions)}")
    print(f"    - 信號長度: {len(signals)}")
    print(f"    - 特徵數據長度: {len(dm.features)}")
    print(f"    - 價格長度: {len(prices)}")
    print(f"    - 日期長度: {len(dates)}")
    
    # 如果長度不匹配，截斷到較短的長度
    min_length = min(len(prices), len(predictions), len(signals))
    if min_length < len(prices):
        print(f"  ⚠ 數據長度不匹配，截斷到 {min_length}")
        prices = prices[-min_length:]
        dates = dates[-min_length:]
        predictions = predictions[-min_length:] if len(predictions) > min_length else predictions
        signals = signals[-min_length:] if len(signals) > min_length else signals
    
    # 運行回測
    backtest_metrics = backtester.run(dates, prices, signals)
    backtester.summary(backtest_metrics)
    
    # ========== 步驟 6：可視化 ==========
    print("\n[步驟 6] 生成可視化報告")
    print("-" * 70)
    
    viz = Visualizer()
    
    # 時間序列圖
    viz.plot_time_series(dates, prices, predictions, signals)
    
    # 投資組合績效
    viz.plot_portfolio_performance(backtester.portfolio_value, dates)
    
    # 特徵權重
    feature_weights = ensemble.baseline.get_feature_weights()
    viz.plot_feature_importance(feature_weights, '特徵權重 (基線模型)')
    
    # 特徵重要性
    importance_gb = ensemble.gb_layer.get_feature_importance()
    viz.plot_feature_importance(importance_gb, '特徵重要性 (梯度提升層)')
    
    # 預測 vs 實際
    viz.plot_prediction_vs_actual(y, predictions)
    
    # 綜合報告
    viz.create_summary_report(backtest_metrics, feature_weights, importance_gb)
    
    # ========== 步驟 7：保存結果 ==========
    print("\n[步驟 7] 保存結果")
    print("-" * 70)
    
    # 保存預測和信號
    # 確保所有數據為一致的長度和類型
    try:
        # 轉換所有數據為列表格式
        dates_list = list(dates) if not isinstance(dates, list) else dates
        prices_list = list(prices) if not isinstance(prices, list) else prices
        predictions_list = list(predictions.flatten() if hasattr(predictions, 'flatten') else predictions)
        signals_list = list(signals.flatten() if hasattr(signals, 'flatten') else signals)
        
        # 確保長度一致
        data_length = len(dates_list)
        prices_list = prices_list[:data_length] if len(prices_list) > data_length else prices_list
        predictions_list = predictions_list[:data_length] if len(predictions_list) > data_length else predictions_list
        signals_list = signals_list[:data_length] if len(signals_list) > data_length else signals_list
        
        # 創建 DataFrame 時明確指定 index
        results_df = pd.DataFrame(
            {
                'date': dates_list,
                'price': prices_list,
                'prediction': predictions_list,
                'signal': signals_list
            },
            index=range(len(dates_list))
        )
        results_df.to_csv('results/predictions.csv', index=False)
        print("✓ 預測結果已保存: results/predictions.csv")
    except Exception as e:
        print(f"⚠ 預測結果保存失敗: {e}")
        import traceback
        traceback.print_exc()
    
    # 保存交易記錄
    try:
        trades_df = backtester.get_results_dataframe()
        if len(trades_df) > 0:
            trades_df.to_csv('results/trades.csv', index=False)
            print("✓ 交易記錄已保存: results/trades.csv")
        else:
            print("⚠ 沒有交易記錄")
    except Exception as e:
        print(f"⚠ 交易記錄保存失敗: {e}")
    
    # 保存指標
    try:
        metrics_df = pd.DataFrame([backtest_metrics])
        metrics_df.to_csv('results/backtest_metrics.csv', index=False)
        print("✓ 回測指標已保存: results/backtest_metrics.csv")
    except Exception as e:
        print(f"⚠ 回測指標保存失敗: {e}")
    
    # ========== 總結 ==========
    print("\n" + "="*70)
    print("✓ 完成！所有結果已保存到 results/ 目錄")
    print("="*70)
    
    # 打印最終建議
    print("\n[交易建議]")
    print("-" * 70)
    
    latest_signal = signals[-1]
    latest_price = prices[-1]
    latest_pred = predictions[-1]
    
    if latest_signal == 1:
        print(f"✓ 當前信號: 買入 USD/TWD")
        print(f"  預測變化: {latest_pred:+.6f}")
    elif latest_signal == -1:
        print(f"✓ 當前信號: 賣出 USD/TWD")
        print(f"  預測變化: {latest_pred:+.6f}")
    else:
        print(f"✓ 當前信號: 無信號 (持倉)")
        print(f"  預測變化: {latest_pred:+.6f}")
    
    print(f"\n當前 USD/TWD 匯率: {latest_price:.4f}")
    print(f"\n免責聲明: 本預測僅用於研究目的，不構成投資建議。")
    print(f"交易外匯存在風險，請根據個人風險承受能力進行交易。")
    
    print("\n" + "="*70)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"\n❌ 錯誤: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
