# 快速開始指南

## 5 分鐘快速上手

### 1️⃣ 安裝環境

```bash
# 進入項目目錄
cd fx_forecast

# 安裝依賴包
pip install -r requirements.txt
```

### 2️⃣ 運行程序

```bash
# 執行主程序（自動完成所有步驟）
python main.py
```

程序會自動執行：
- ✅ 下載最新數據
- ✅ 生成特徵
- ✅ 訓練模型
- ✅ 生成預測
- ✅ 執行回測
- ✅ 生成圖表

### 3️⃣ 查看結果

所有結果保存在 `results/` 目錄：

```
results/
├── predictions.csv           # 預測值和信號
├── trades.csv               # 交易詳情
├── backtest_metrics.csv     # 績效指標
├── timeseries_forecast.png  # 時間序列圖
├── portfolio_performance.png # 投資組合績效
├── prediction_vs_actual.png # 預測對比
├── summary_report.png       # 綜合報告
└── *.png                    # 其他圖表
```

## 📊 理解輸出

### 預測信號含義

| 信號 | 含義 | 建議 |
|------|------|------|
| **買入 (+1)** | 預測 USD/TWD 上升 | 買入美元/賣出台幣 |
| **賣出 (-1)** | 預測 USD/TWD 下跌 | 賣出美元/買入台幣 |
| **無信號 (0)** | 信號不明確 | 持倉或觀望 |

### 績效指標

- **年化收益率**: 按年化計算的投資回報率
  - 目標: > 10% 為良好表現
  
- **Sharpe 比率**: 風險調整後的收益
  - 目標: > 1.0 為良好，> 2.0 為優秀
  
- **最大回撤**: 最大虧損幅度
  - 目標: < -20% 為可接受
  
- **勝率**: 盈利交易的比例
  - 目標: > 50% 為正期望值

## 🔧 自訂參數

編輯 `config.py` 調整模型行為：

```python
# 回測設定
BACKTEST_CONFIG = {
    'initial_capital': 100000,      # 初始資本金
    'position_size': 0.5,           # 每筆交易投入比例
    'transaction_cost': 0.0001,     # 交易成本（0.01%）
}

# 模型參數
ELASTIC_NET_CONFIG = {
    'alpha': 0.01,      # 正則化強度，越大越強
    'l1_ratio': 0.5,    # L1 vs L2 平衡
}
```

## 💻 Python 代碼示例

### 基本使用

```python
from data_manager import DataManager
from models.ensemble_model import EnsembleModel

# 1. 準備數據
dm = DataManager()
dm.download_price_data()
dm.generate_features()
X, y = dm.get_features_for_modeling()

# 2. 訓練模型
ensemble = EnsembleModel()
ensemble.train(X, y)

# 3. 生成預測
pred = ensemble.predict(X[-20:])  # 最後 20 天的預測
signal = ensemble.generate_signal(pred)

# 4. 查看結果
print(f"最新信號: {signal[-1]}")
print(f"最新預測: {pred[-1]:.6f}")
```

### 獲取特徵重要性

```python
# 基線模型的特徵權重
weights = ensemble.baseline.get_feature_weights()
print(weights)

# 梯度提升模型的特徵重要性
importance = ensemble.gb_layer.get_feature_importance()
print(importance)
```

### 識別市場狀態

```python
# 獲取當前市場狀態
recent_residuals = y - ensemble.baseline.predict(X)
state, confidence = ensemble.hmm_layer.get_current_state(
    recent_residuals[-20:].values
)

state_name = ['低波動', '高波動'][state]
print(f"當前市場狀態: {state_name} (信心度: {confidence:.2%})")
```

## 🚨 常見問題

### Q: 需要多久的數據？
**A**: 系統自動下載 2014 年至今的數據（約 12 年），足以訓練穩健的模型。

### Q: 預測準確性如何？
**A**: 模型 R² 通常在 0.3-0.5 之間。這是可以的，因為匯率受多因素影響。交易策略的目標是獲得正期望值，而非完美預測。

### Q: 多久應該重新訓練模型？
**A**: 建議 1-3 個月重新訓練一次，以適應市場環境變化。

### Q: 可以用於實時交易嗎？
**A**: 不建議直接用於實時交易。應在紙上交易(模擬交易)中驗證，並結合其他風險管理工具。

### Q: 預測失敗怎麼辦？
**A**: 檢查：
1. 數據是否正確下載
2. 特徵是否有 NaN 值
3. 市場狀態是否發生劇烈變化
4. 是否需要重新訓練模型

## 📖 進階學習

### 閱讀代碼

建議按以下順序理解代碼：
1. `config.py` - 理解全局配置
2. `data_manager.py` - 了解特徵工程
3. `models/baseline_model.py` - Elastic Net 基線
4. `models/gradient_boosting_layer.py` - XGBoost 改進
5. `models/hmm_layer.py` - 制度轉換
6. `models/ensemble_model.py` - 三層集成
7. `backtester.py` - 回測邏輯
8. `main.py` - 完整流程

### 進階改進

嘗試以下改進：

```python
# 1. 添加新特徵
# 在 DataManager.generate_features() 中加入：
df['new_feature'] = ...

# 2. 調整模型超參數
# 在 config.py 中修改：
GB_CONFIG['n_estimators'] = 200

# 3. 集成其他模型
# 創建新的 models/attention_layer.py
```

## 📞 獲取幫助

- 查看完整文檔: `README.md`
- 查看配置說明: `config.py` 中的註釋
- 查看模型文檔: `models/` 中各個文件的說明
- 檢查錯誤信息和 traceback

---

**提示**: 第一次運行會下載大量數據，可能需要 5-10 分鐘。之後的運行會使用本地緩存，速度會快得多。

祝你交易順利！ 📈
