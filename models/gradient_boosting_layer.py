"""
Nonlinear Layer: Gradient Boosting Machine
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from config import GB_CONFIG, MODEL_CONFIG


class GradientBoostingLayer:
    """
    非線性層：梯度提升機
    
    用於捕捉特徵之間的非線性交互項。
    基本思想是通過迭代添加決策樹來改進基線模型的預測。
    
    核心邏輯：
    g(x_t) = Σ f_m(x_t)  (逐步添加樹的預測)
    """
    
    def __init__(self):
        self.model = xgb.XGBRegressor(
            n_estimators=GB_CONFIG['n_estimators'],
            learning_rate=GB_CONFIG['learning_rate'],
            max_depth=GB_CONFIG['max_depth'],
            subsample=GB_CONFIG['subsample'],
            colsample_bytree=GB_CONFIG['colsample_bytree'],
            random_state=MODEL_CONFIG['random_state'],
            verbosity=0
        )
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.residuals_train = None  # 用於捕捉基線模型的殘差
        
    def train(self, X, y, baseline_predictions=None, test_size=None):
        """
        訓練梯度提升模型
        
        參數:
            X: 特徵矩陣
            y: 目標變數
            baseline_predictions: 基線模型的預測值
                如果提供，則學習基線模型的殘差（改進）
            test_size: 測試集比例
        """
        if test_size is None:
            test_size = MODEL_CONFIG['test_size']
            
        # 保存特徵名稱
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
        
        # 分割數據
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=MODEL_CONFIG['random_state']
        )
        
        # 如果提供基線預測，則學習殘差
        if baseline_predictions is not None:
            baseline_train, baseline_test = train_test_split(
                baseline_predictions,
                test_size=test_size,
                random_state=MODEL_CONFIG['random_state']
            )
            y_train_target = y_train - baseline_train
            y_test_target = y_test - baseline_test
            print("梯度提升層將學習基線模型的殘差（非線性改進）")
        else:
            y_train_target = y_train
            y_test_target = y_test
        
        # 標準化特徵
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 訓練模型
        self.model.fit(
            X_train_scaled, y_train_target,
            eval_set=[(X_test_scaled, y_test_target)],
            verbose=False
        )
        
        # 存儲數據
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train_target
        self.y_test = y_test_target
        
        # 評估
        train_score = self.model.score(X_train_scaled, y_train_target)
        test_score = self.model.score(X_test_scaled, y_test_target)
        
        print(f"梯度提升層訓練完成")
        print(f"訓練集 R²: {train_score:.4f}")
        print(f"測試集 R²: {test_score:.4f}")
        
        return train_score, test_score
    
    def predict(self, X):
        """預測非線性改進項"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self, importance_type='gain'):
        """獲取特徵重要性"""
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        
        # 轉換為 DataFrame
        importance_df = pd.DataFrame({
            'feature': importance.keys(),
            'importance': importance.values()
        }).sort_values('importance', ascending=False)
        
        # 映射到原始特徵名稱
        if self.feature_names:
            feature_map = {f'f{i}': name for i, name in enumerate(self.feature_names)}
            importance_df['feature'] = importance_df['feature'].map(feature_map)
        
        print(f"\n特徵重要性 (梯度提升層):")
        print(importance_df)
        
        return importance_df
    
    def summary(self):
        """打印模型摘要"""
        print("\n" + "="*50)
        print("梯度提升層摘要")
        print("="*50)
        print(f"模型類型: XGBoost")
        print(f"樹的數量: {GB_CONFIG['n_estimators']}")
        print(f"學習率: {GB_CONFIG['learning_rate']}")
        print(f"最大深度: {GB_CONFIG['max_depth']}")
        print(f"特徵數量: {len(self.feature_names)}")
        print(f"訓練樣本數: {len(self.y_train)}")
        print(f"測試樣本數: {len(self.y_test)}")
        print("="*50)
        
        self.get_feature_importance()
