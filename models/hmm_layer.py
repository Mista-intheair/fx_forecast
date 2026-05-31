"""
Regime Switching Layer: Hidden Markov Model
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from config import HMM_CONFIG


class HMMLayer:
    """
    制度轉換層：隱藏馬可夫模型
    
    用於識別市場中的不同狀態（低波動/高波動）。
    根據不同的市場狀態動態調整預測權重。
    
    應用場景：
    - 低波動狀態：趨勢性較強，可信賴度高
    - 高波動狀態：不確定性高，降低信號強度
    """
    
    def __init__(self):
        self.model = GaussianHMM(
            n_components=HMM_CONFIG['n_components'],
            covariance_type=HMM_CONFIG['covariance_type'],
            n_iter=HMM_CONFIG['n_iter'],
            random_state=42
        )
        self.states = None
        self.state_names = ['低波動', '高波動']  # 假設 2 個狀態
        
    def train(self, residuals):
        """
        訓練 HMM
        
        參數:
            residuals: 基線模型的殘差序列
                使用殘差來識別模型表現好/差的時期，
                代理市場狀態的轉換
        """
        
        # 准備數據：將殘差轉換為觀測序列
        # 使用絕對殘差的 log 作為觀測值
        observations = np.log(np.abs(residuals) + 1e-6).reshape(-1, 1)
        
        # 訓練模型
        self.model.fit(observations)
        
        # 預測隱藏狀態
        self.states = self.model.predict(observations)
        
        print(f"HMM 層訓練完成")
        print(f"識別的狀態轉移矩陣:")
        print(self.model.transmat_)
        
        self._print_state_statistics(residuals)
        
    def _print_state_statistics(self, residuals):
        """打印各個狀態的統計量"""
        print(f"\n市場狀態統計:")
        for state in range(HMM_CONFIG['n_components']):
            mask = self.states == state
            state_residuals = residuals[mask]
            print(f"\n{self.state_names[state]}:")
            print(f"  出現次數: {mask.sum()} ({mask.sum()/len(mask)*100:.1f}%)")
            print(f"  平均絕對誤差: {np.abs(state_residuals).mean():.6f}")
            print(f"  標準差: {state_residuals.std():.6f}")
    
    def get_current_state(self, recent_residuals):
        """
        預測當前市場狀態
        
        參數:
            recent_residuals: 最近的殘差序列
        
        返回:
            state: 當前狀態（0 或 1）
            confidence: 狀態的置信度
        """
        observations = np.log(np.abs(recent_residuals) + 1e-6).reshape(-1, 1)
        state = self.model.predict(observations)[-1]
        
        # 計算置信度（基於狀態轉移概率）
        # 這是一個簡化版本
        confidence = np.max(self.model.transmat_[state])
        
        return state, confidence
    
    def get_state_adjustment_factor(self, state):
        """
        根據市場狀態獲取預測調整因子
        
        低波動狀態：調整因子 > 1.0（增加信號強度）
        高波動狀態：調整因子 < 1.0（降低信號強度）
        """
        # 計算各狀態的方差
        variances = [np.diag(cov).mean() for cov in self.model.covars_]
        
        # 標準化方差
        min_var = min(variances)
        max_var = max(variances)
        
        if state == 0:  # 低波動狀態
            adjustment = 1.0 + 0.5 * (max_var - variances[state]) / (max_var - min_var)
        else:  # 高波動狀態
            adjustment = 1.0 - 0.3 * (variances[state] - min_var) / (max_var - min_var)
        
        return adjustment
    
    def summary(self):
        """打印模型摘要"""
        print("\n" + "="*50)
        print("HMM 層摘要")
        print("="*50)
        print(f"模型類型: Gaussian HMM")
        print(f"狀態數量: {HMM_CONFIG['n_components']}")
        print(f"協方差類型: {HMM_CONFIG['covariance_type']}")
        print(f"識別的狀態序列長度: {len(self.states) if self.states is not None else 'N/A'}")
        print("="*50)
