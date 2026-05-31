"""
Baseline Model: Elastic Net Regression
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from config import ELASTIC_NET_CONFIG, MODEL_CONFIG


class BaselineModel:
    """
    基線模型：正則化線性回歸
    
    使用 Elastic Net 結合 L1 和 L2 正則化，
    對特徵進行線性組合預測匯率變化。
    
    方程式：
    y = α + Σ(w_k * x_k)
    
    其中 w_k 是特徵權重，由 Elastic Net 學習。
    """
    
    def __init__(self):
        self.model = ElasticNet(
            alpha=ELASTIC_NET_CONFIG['alpha'],
            l1_ratio=ELASTIC_NET_CONFIG['l1_ratio'],
            max_iter=ELASTIC_NET_CONFIG['max_iter'],
            random_state=MODEL_CONFIG['random_state']
        )
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
    def train(self, X, y, test_size=None):
        """訓練模型"""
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
        
        # 標準化特徵
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 訓練模型
        self.model.fit(X_train_scaled, y_train)
        
        # 存儲數據
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        
        # 評估
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        print(f"基線模型訓練完成")
        print(f"訓練集 R²: {train_score:.4f}")
        print(f"測試集 R²: {test_score:.4f}")
        
        return train_score, test_score
    
    def predict(self, X):
        """預測"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def get_feature_weights(self):
        """獲取特徵權重"""
        weights = pd.DataFrame({
            'feature': self.feature_names,
            'weight': self.model.coef_,
            'abs_weight': np.abs(self.model.coef_)
        }).sort_values('abs_weight', ascending=False)
        
        print("\n特徵權重 (基線模型):")
        print(weights)
        
        return weights
    
    def get_residuals(self):
        """獲取訓練集殘差"""
        predictions = self.model.predict(self.X_train)
        residuals = self.y_train - predictions
        return residuals
    
    def summary(self):
        """打印模型摘要"""
        print("\n" + "="*50)
        print("基線模型摘要")
        print("="*50)
        print(f"模型類型: Elastic Net")
        print(f"Alpha: {ELASTIC_NET_CONFIG['alpha']}")
        print(f"L1 Ratio: {ELASTIC_NET_CONFIG['l1_ratio']}")
        print(f"特徵數量: {len(self.feature_names)}")
        print(f"訓練樣本數: {len(self.y_train)}")
        print(f"測試樣本數: {len(self.y_test)}")
        print(f"模型截距: {self.model.intercept_:.6f}")
        print("="*50)
        
        self.get_feature_weights()
