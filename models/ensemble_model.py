"""
Ensemble Model: Combining all three layers
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import sys
import os

# 添加項目路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.baseline_model import BaselineModel
from models.gradient_boosting_layer import GradientBoostingLayer
from models.hmm_layer import HMMLayer


class EnsembleModel:
    """
    集成模型：結合三個層
    
    架構：
    1. 基線模型 (Elastic Net) - 捕捉線性關係
    2. 梯度提升層 - 捕捉非線性交互
    3. HMM 層 - 識別市場制度轉換，動態調整
    
    最終預測：
    y_pred = baseline_pred + gb_pred + hmm_adjustment * gb_pred
    """
    
    def __init__(self):
        self.baseline = BaselineModel()
        self.gb_layer = GradientBoostingLayer()
        self.hmm_layer = HMMLayer()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def train(self, X, y):
        """
        訓練完整的集成模型
        
        訓練流程：
        1. 訓練基線模型
        2. 計算基線殘差
        3. 訓練梯度提升層（學習殘差）
        4. 訓練 HMM 層（識別市場狀態）
        """
        print("\n" + "="*60)
        print("開始訓練集成模型 (USD/TWD 匯率預測)")
        print("="*60)
        
        # 第一步：訓練基線模型
        print("\n[步驟 1] 訓練基線模型 (Elastic Net)")
        print("-" * 60)
        self.baseline.train(X, y)
        
        # 獲取基線預測
        baseline_pred = self.baseline.predict(X if isinstance(X, np.ndarray) else X.values)
        baseline_pred_full = self.baseline.predict(
            X if isinstance(X, np.ndarray) else X.values
        )
        
        # 第二步：訓練梯度提升層
        print("\n[步驟 2] 訓練梯度提升層 (XGBoost)")
        print("-" * 60)
        self.gb_layer.train(X, y, baseline_predictions=baseline_pred_full)
        
        # 計算基線殘差（用於 HMM）
        baseline_residuals = y - baseline_pred_full
        
        # 第三步：訓練 HMM 層
        print("\n[步驟 3] 訓練 HMM 層 (制度轉換)")
        print("-" * 60)
        self.hmm_layer.train(baseline_residuals.values)
        
        # 存儲數據
        self.X_train = X if isinstance(X, np.ndarray) else X.values
        self.y_train = y if isinstance(y, np.ndarray) else y.values
        
        print("\n" + "="*60)
        print("集成模型訓練完成！")
        print("="*60)
        
    def predict(self, X, return_components=False):
        """
        生成集成預測
        
        參數:
            X: 輸入特徵
            return_components: 是否返回各個分量
        
        返回:
            predictions: 集成預測
            或 (predictions, baseline_pred, gb_pred, adjustment_factor)
        """
        X_values = X if isinstance(X, np.ndarray) else X.values
        
        # 基線預測
        baseline_pred = self.baseline.predict(X_values)
        
        # 梯度提升預測（非線性改進）
        gb_pred = self.gb_layer.predict(X_values)
        
        # HMM 狀態和調整因子
        # 使用最後的殘差來判斷當前狀態
        recent_residuals = self.y_train - self.baseline.predict(self.X_train)
        state, confidence = self.hmm_layer.get_current_state(recent_residuals[-20:])
        adjustment = self.hmm_layer.get_state_adjustment_factor(state)
        
        # 集成預測
        ensemble_pred = baseline_pred + gb_pred + adjustment * gb_pred * 0.1
        
        if return_components:
            return ensemble_pred, baseline_pred, gb_pred, adjustment
        else:
            return ensemble_pred
    
    def evaluate(self, X, y):
        """評估模型性能"""
        y_pred = self.predict(X)
        y_values = y if isinstance(y, np.ndarray) else y.values
        
        mse = mean_squared_error(y_values, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_values, y_pred)
        r2 = r2_score(y_values, y_pred)
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
    
    def generate_signal(self, prediction):
        """
        從預測值生成交易信號
        
        邏輯：
        - 預測值 > 正閾值：買入信號（看漲 USD/TWD）
        - 預測值 < 負閾值：賣出信號（看跌 USD/TWD）
        - 否則：無信號
        """
        # 使用 1 個標準差作為閾值
        threshold = prediction.std() * 0.5
        
        signals = np.zeros(len(prediction))
        signals[prediction > threshold] = 1   # 買入
        signals[prediction < -threshold] = -1  # 賣出
        
        return signals
    
    def summary(self):
        """打印完整的模型摘要"""
        print("\n" + "="*60)
        print("集成模型完整摘要")
        print("="*60)
        
        print("\n[模型架構]")
        print("""
層次 1: 基線模型 (Elastic Net)
  └─ 預測：y = α + Σ(w_k * x_k)
  
層次 2: 非線性層 (梯度提升機)
  └─ 預測：g(x) = Σ f_m(x)  [捕捉交互項]
  
層次 3: 制度轉換層 (HMM)
  └─ 功能：識別市場狀態，動態調整
        """)
        
        print("\n[集成預測公式]")
        print("y_pred = baseline_pred + gb_pred + adjustment × gb_pred × 0.1")
        
        print("\n[模型詳情]")
        self.baseline.summary()
        self.gb_layer.summary()
        self.hmm_layer.summary()
        
        print("\n" + "="*60)


if __name__ == '__main__':
    print("集成模型模塊已加載")
