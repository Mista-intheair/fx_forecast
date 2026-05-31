"""
Test Module for FX Forecast System

簡單的單元測試來驗證各個組件
"""

import sys
import os

# 添加項目路徑
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from models.baseline_model import BaselineModel
from models.gradient_boosting_layer import GradientBoostingLayer
from models.hmm_layer import HMMLayer


def test_baseline_model():
    """測試基線模型"""
    print("\n" + "="*50)
    print("測試 1: 基線模型 (Elastic Net)")
    print("="*50)
    
    # 生成示例數據
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X[:, 0] * 0.5 + X[:, 1] * -0.3 + np.random.randn(100) * 0.1
    
    X = pd.DataFrame(X, columns=['f1', 'f2', 'f3', 'f4', 'f5'])
    y = pd.Series(y)
    
    # 訓練模型
    model = BaselineModel()
    train_score, test_score = model.train(X, y)
    
    # 驗證
    assert train_score > 0, "訓練得分應大於 0"
    assert test_score > 0, "測試得分應大於 0"
    
    # 預測
    pred = model.predict(X.iloc[:10])
    assert len(pred) == 10, "預測長度應為 10"
    
    print("✓ 基線模型測試通過")
    return True


def test_gradient_boosting_layer():
    """測試梯度提升層"""
    print("\n" + "="*50)
    print("測試 2: 梯度提升層 (XGBoost)")
    print("="*50)
    
    # 生成示例數據
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X[:, 0] * X[:, 1] + X[:, 2]**2 + np.random.randn(100) * 0.1
    
    X = pd.DataFrame(X, columns=['f1', 'f2', 'f3', 'f4', 'f5'])
    y = pd.Series(y)
    
    # 訓練模型
    gb = GradientBoostingLayer()
    train_score, test_score = gb.train(X, y)
    
    # 驗證
    assert train_score > 0, "訓練得分應大於 0"
    
    # 預測
    pred = gb.predict(X.iloc[:10])
    assert len(pred) == 10, "預測長度應為 10"
    
    print("✓ 梯度提升層測試通過")
    return True


def test_hmm_layer():
    """測試 HMM 層"""
    print("\n" + "="*50)
    print("測試 3: HMM 層 (制度轉換)")
    print("="*50)
    
    # 生成示例殘差序列
    np.random.seed(42)
    residuals = np.concatenate([
        np.random.normal(0, 0.01, 50),      # 低波動
        np.random.normal(0, 0.1, 50)        # 高波動
    ])
    
    # 訓練模型
    hmm = HMMLayer()
    hmm.train(residuals)
    
    # 驗證
    assert hmm.states is not None, "應識別出狀態"
    assert len(hmm.states) == len(residuals), "狀態長度應與輸入相同"
    
    # 測試狀態預測
    recent = residuals[-20:]
    state, confidence = hmm.get_current_state(recent)
    assert state in [0, 1], "狀態應為 0 或 1"
    assert 0 <= confidence <= 1, "信心度應在 0-1 之間"
    
    # 測試調整因子
    adjustment = hmm.get_state_adjustment_factor(state)
    assert adjustment > 0, "調整因子應大於 0"
    
    print("✓ HMM 層測試通過")
    return True


def test_data_generation():
    """測試數據生成"""
    print("\n" + "="*50)
    print("測試 4: 數據生成")
    print("="*50)
    
    # 生成示例特徵
    np.random.seed(42)
    n_samples = 100
    
    X = pd.DataFrame({
        'usd_twd_ret': np.random.randn(n_samples),
        'dxy_ret': np.random.randn(n_samples),
        'volatility': np.abs(np.random.randn(n_samples)),
        'price_momentum': np.random.randn(n_samples),
        'mean_reversion': np.random.randn(n_samples),
        'dxy_correlation': np.random.uniform(-1, 1, n_samples)
    })
    
    y = pd.Series(np.random.randn(n_samples) * 0.01)
    
    # 驗證
    assert len(X) == n_samples, "特徵數量應為 100"
    assert len(y) == n_samples, "目標變數長度應為 100"
    assert not X.isnull().any().any(), "特徵應無 NaN 值"
    assert not y.isnull().any(), "目標變數應無 NaN 值"
    
    print("✓ 數據生成測試通過")
    return True


def run_all_tests():
    """運行所有測試"""
    print("\n" + "="*70)
    print("美元/台幣匯率預測系統 - 單元測試")
    print("="*70)
    
    tests = [
        test_baseline_model,
        test_gradient_boosting_layer,
        test_hmm_layer,
        test_data_generation,
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            failed += 1
            print(f"❌ 測試失敗: {e}")
            import traceback
            traceback.print_exc()
    
    # 總結
    print("\n" + "="*70)
    print(f"測試結果: {passed} 通過, {failed} 失敗")
    print("="*70)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
