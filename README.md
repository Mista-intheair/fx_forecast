# 美元/台幣匯率預測系統

一個基於機器學習的中期匯率預測框架，結合了宏觀基本面與市場微觀結構信號。

## 📊 系統概述

該系統採用三層集成模型架構，旨在準確預測美元/台幣匯率方向：

```
輸入特徵 (利率差、DXY、波動率等)
    ↓
┌─────────────────────────────────────────┐
│ 層次 1: 基線模型 (Elastic Net)          │  → 捕捉線性關係
│ y = α + Σ(w_k * x_k)                   │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ 層次 2: 非線性層 (梯度提升機)          │  → 捕捉特徵交互
│ g(x) = Σ f_m(x)                        │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ 層次 3: 制度轉換 (隱藏馬可夫模型)      │  → 識別市場狀態
│ 低波動 vs 高波動 狀態轉換               │
└─────────────────────────────────────────┘
    ↓
集成預測: baseline + gb_pred + hmm_adjustment
```

## 🎯 核心特性

- ✅ **三層集成架構** - 線性、非線性、制度轉換三層協同預測
- ✅ **宏觀經濟指標** - 集成利率差、DXY、波動率等多源信號
- ✅ **真實回測框架** - 模擬交易成本、手續費、滑點
- ✅ **風險管理** - 基於模型狀態的動態信號調整
- ✅ **完整可視化** - 預測路徑、交易信號、績效指標等
- ✅ **易於擴展** - 模塊化設計，便於集成新的特徵或模型

## 📁 項目結構

```
fx_forecast/
├── config.py                    # 全局配置
├── data_manager.py             # 數據下載與特徵生成
├── main.py                     # 主程序入口
├── backtester.py               # 回測引擎
├── visualizer.py               # 可視化工具
│
├── models/
│   ├── baseline_model.py       # Elastic Net 基線模型
│   ├── gradient_boosting_layer.py # XGBoost 非線性層
│   ├── hmm_layer.py            # HMM 制度轉換層
│   └── ensemble_model.py       # 三層集成模型
│
├── data/                        # 數據目錄
│   └── features.csv            # 特徵數據
│
├── results/                     # 結果輸出
│   ├── predictions.csv         # 預測值和信號
│   ├── trades.csv              # 交易記錄
│   ├── backtest_metrics.csv    # 回測指標
│   └── *.png                   # 可視化圖表
│
└── requirements.txt            # Python 依賴包
```

## 🚀 快速開始

### 1. 安裝依賴

```bash
cd /path/to/fx_forecast
pip install -r requirements.txt
```

### 2. 運行完整流程

```bash
python main.py
```

該命令會執行以下步驟：
1. 下載美元/台幣歷史數據
2. 生成模型特徵
3. 訓練三層集成模型
4. 生成預測和交易信號
5. 執行回測
6. 生成可視化報告

### 3. 查看結果

所有結果保存在 `results/` 目錄中：
- `predictions.csv` - 預測值和交易信號
- `trades.csv` - 詳細交易記錄
- `backtest_metrics.csv` - 績效指標
- `*.png` - 圖表報告

## 📈 金融理論基礎

### 1. 基線模型 (Elastic Net)

**原理**: 正則化線性回歸

$$\hat{y} = \alpha + \sum_{k=1}^{K} w_k x_k$$

其中 $w_k$ 是特徵權重，通過最小化以下目標函數學習：

$$L = \frac{1}{2n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda_1 \sum_k |w_k| + \lambda_2 \sum_k w_k^2$$

**優點**:
- 易於解釋，權重代表每個因子的邊際影響
- 計算效率高
- 特別適合線性關係較強的數據

### 2. 非線性層 (梯度提升機)

**原理**: 通過迭代添加決策樹捕捉非線性交互

$$g(x) = \sum_{m=1}^{M} f_m(x)$$

其中每個 $f_m$ 是一棵決策樹，依次優化前面樹的殘差。

**優點**:
- 能捕捉複雜的特徵交互
- 自動特徵選擇
- 對異常值的魯棒性強

### 3. 制度轉換層 (隱藏馬可夫模型)

**原理**: 識別市場中的隱藏狀態，並根據狀態調整預測

市場假設存在兩個隱藏狀態：
- **低波動狀態**: 市場穩定，趨勢性強
- **高波動狀態**: 市場動盪，不確定性高

根據當前狀態，動態調整集成預測的權重。

**應用**:
- 低波動狀態時，增強信號強度 (adjustment > 1.0)
- 高波動狀態時，削弱信號強度 (adjustment < 1.0)

## 💡 使用場景

### 中期交易 (1-4 週)

預測 1-4 週的美元/台幣方向性運動

```python
from models.ensemble_model import EnsembleModel
from data_manager import DataManager

# 準備數據
dm = DataManager()
dm.download_price_data()
dm.generate_features()
X, y = dm.get_features_for_modeling()

# 訓練模型
ensemble = EnsembleModel()
ensemble.train(X, y)

# 生成預測
pred = ensemble.predict(X[-1:])
signal = ensemble.generate_signal(pred)
print(f"交易信號: {signal}")
```

### 風險管理

基於市場狀態調整頭寸大小

```python
# 獲取當前市場狀態
recent_residuals = y - ensemble.baseline.predict(X)
state, conf = ensemble.hmm_layer.get_current_state(recent_residuals[-20:])
adjustment = ensemble.hmm_layer.get_state_adjustment_factor(state)

# 根據狀態調整頭寸
position_size = base_size * adjustment
```

## 📊 評估指標

### 預測準確性
- **R² 得分**: 解釋方差比例
- **RMSE**: 均方根誤差
- **MAE**: 平均絕對誤差

### 交易績效
- **年化收益率**: 按年化計算的總收益
- **Sharpe 比率**: 風險調整的收益（高於 1.0 為好）
- **最大回撤**: 最差的虧損幅度（絕對值越小越好）
- **勝率**: 盈利交易的比例
- **交易次數**: 策略活躍度

## 🔧 配置說明

編輯 `config.py` 調整模型參數：

```python
# Elastic Net 超參數
ELASTIC_NET_CONFIG = {
    'alpha': 0.01,          # 正則化強度
    'l1_ratio': 0.5,        # L1 vs L2 比例
    'max_iter': 10000,
}

# XGBoost 超參數
GB_CONFIG = {
    'n_estimators': 100,    # 樹的數量
    'learning_rate': 0.1,   # 學習速率
    'max_depth': 5,         # 樹的最大深度
}

# 回測設定
BACKTEST_CONFIG = {
    'initial_capital': 100000,      # 初始資本
    'position_size': 0.5,           # 每次交易使用的資本比例
    'transaction_cost': 0.0001,     # 交易成本
}
```

## 📚 延伸研究

### 模型改進方向

1. **特徵工程**
   - 加入高頻交易微觀結構指標
   - 集成市場情緒指標 (VIX 等)
   - 考慮跨市場相關性

2. **模型架構**
   - 動態特徵權重調整
   - 多時間尺度集成
   - 神經網絡層的集成

3. **風險管理**
   - 基於 CVaR 的頭寸管理
   - 動態止損機制
   - 投資組合級別的風險平衡

### 回測驗證

- 時間序列交叉驗證（Walk-Forward）
- 蒙特卡洛模擬
- 壓力測試（政策沖擊、黑天鵝事件）

## ⚠️ 免責聲明

本系統僅供研究和教育用途，**不構成任何投資建議**。

交易外匯涉及高度風險：
- 過往績效不代表未來表現
- 預測可能存在偏差
- 應根據個人風險承受能力進行交易
- 建議在真實交易前充分測試

## 📖 參考文獻

1. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System
3. Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*
4. Fabozzi, F. J., & Markowitz, H. M. (2011). *The Theory and Practice of Investment Management*

## 📞 聯繫方式

如有問題或建議，歡迎通過以下方式聯繫：
- 項目 GitHub: [Mista-intheair/fx_forecast](https://github.com/Mista-intheair)
- Email: 可透過 GitHub 個人頁面了解

---

**最後更新**: 2026年5月31日
