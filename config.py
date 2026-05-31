"""
Configuration for USD/TWD FX Forecast Model
"""

# Data Settings
DATA_CONFIG = {
    'usd_twd_ticker': 'USDTWD=X',  # Yahoo Finance 美元/台幣
    'dxy_ticker': 'UUP',            # ProShares Ultra Dollar ETF（追蹤美元指數）
    'start_date': '2014-01-01',
    'end_date': None,               # None 表示今日
}

# Feature Settings
FEATURE_CONFIG = {
    'rate_diff_window': 5,          # 利率差異計算窗口
    'dxy_return_window': 5,         # DXY 回報窗口
    'foreign_flow_window': 10,      # 外資流窗口
    'risk_sentiment_window': 5,     # 風險情緒窗口
}

# Model Settings
MODEL_CONFIG = {
    'test_size': 0.2,
    'random_state': 42,
    'cv_folds': 5,
}

# Elastic Net Settings
ELASTIC_NET_CONFIG = {
    'alpha': 0.01,
    'l1_ratio': 0.5,
    'max_iter': 10000,
}

# Gradient Boosting Settings
GB_CONFIG = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
}

# Hidden Markov Model Settings
HMM_CONFIG = {
    'n_components': 2,              # 低波動/高波動
    'covariance_type': 'full',
    'n_iter': 1000,
}

# Forecast Settings
FORECAST_CONFIG = {
    'horizon': 20,                  # 預測期限（日數）
    'confidence_level': 0.95,       # 信心水平
}

# Backtesting Settings
BACKTEST_CONFIG = {
    'initial_capital': 100000,      # 初始資本
    'position_size': 0.5,           # 頭寸規模（資本百分比）
    'transaction_cost': 0.0001,     # 交易成本
}
