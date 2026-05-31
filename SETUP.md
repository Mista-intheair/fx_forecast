# 美元/台幣匯率預測系統 - 安裝指南

## 系統要求

- Python 3.8 或更高版本
- 2GB RAM（最低）
- 500MB 磁碟空間
- 網路連接（用於下載數據）

## 安裝步驟

### 方式 1: 使用啟動腳本（推薦）

```bash
# 進入項目目錄
cd fx_forecast

# 使用啟動腳本（自動創建虛擬環境並安裝依賴）
bash run.sh
```

啟動腳本會自動：
1. 檢查 Python 版本
2. 創建虛擬環境 (venv)
3. 安裝所有依賴包
4. 運行程序

### 方式 2: 手動安裝

```bash
# 進入項目目錄
cd fx_forecast

# 創建虛擬環境
python3 -m venv venv

# 激活虛擬環境
# 在 macOS/Linux:
source venv/bin/activate
# 或在 Windows:
# venv\Scripts\activate

# 升級 pip
pip install --upgrade pip

# 安裝依賴包
pip install -r requirements.txt

# 運行程序
python main.py
```

## 依賴包列表

| 包名 | 版本 | 用途 |
|------|------|------|
| numpy | 1.24.3 | 數值計算 |
| pandas | 2.0.3 | 數據處理 |
| scikit-learn | 1.3.0 | 機器學習基礎 |
| xgboost | 2.0.2 | 梯度提升機 |
| hmmlearn | 0.3.0 | 隱藏馬可夫模型 |
| yfinance | 0.2.28 | 數據下載 |
| matplotlib | 3.7.2 | 圖表繪製 |
| seaborn | 0.12.2 | 統計圖表 |
| scipy | 1.11.1 | 科學計算 |

## 常見問題排查

### 0. NumPy 構建失敗（最常見）

**症狀**: `Failed to build 'numpy' when getting requirements to build wheel`

**原因**: macOS 缺少 Xcode Command Line Tools，或 pip 版本過舊

**解決方案**:

```bash
# 方案 A: 安裝 Xcode Command Line Tools（推薦）
xcode-select --install

# 然後升級 pip、setuptools、wheel
pip install --upgrade pip setuptools wheel

# 重新安裝依賴
pip install -r requirements.txt
```

如果仍然失敗，嘗試以下方案：

```bash
# 方案 B: 使用預編譯的 NumPy（速度更快）
pip install --upgrade pip setuptools wheel
pip install numpy==1.26.0  # 先單獨安裝 numpy
pip install -r requirements.txt
```

或者使用 conda（如果已安裝）：

```bash
# 方案 C: 使用 conda 管理環境
conda create -n fx_forecast python=3.11
conda activate fx_forecast
pip install -r requirements.txt
```

### 1. 下載數據失敗

**症狀**: `Failed to download data from Yahoo Finance`

**解決方案**:
```bash
# 檢查網路連接
ping github.com

# 手動更新 yfinance
pip install --upgrade yfinance

# 重新運行程序
python main.py
```

### 2. 導入錯誤

**症狀**: `ModuleNotFoundError: No module named 'xgboost'`

**解決方案**:
```bash
# 確保虛擬環境已激活
source venv/bin/activate  # macOS/Linux

# 重新安裝依賴
pip install -r requirements.txt -v
```

### 2.5. Pandas DataFrame 構建錯誤

**症狀**: `ValueError: If using all scalar values, you must pass an index`

**原因**: 數據長度不一致或類型不匹配

**解決方案**:
```bash
# 刪除舊的特徵數據
rm -f data/features.csv

# 確保虛擬環境已激活
source venv/bin/activate

# 清除緩存
pip cache purge

# 重新運行程序（會顯示調試信息）
python main.py
```

如果仍然失敗，嘗試使用更短的數據期間：
```python
# 在 config.py 中減少數據量
DATA_CONFIG = {
    'start_date': '2023-01-01',  # 使用更短的時間段
}
```

### 3. 虛擬環境問題

**症狀**: `command not found: python` 或 `command not found: pip`

**解決方案**:
```bash
# 確保已激活虛擬環境
source venv/bin/activate  # macOS/Linux
# 或
venv\Scripts\activate  # Windows

# 驗證虛擬環境
which python  # 應顯示 venv 內的路徑
```

### 4. 記憶體不足

**症狀**: `MemoryError` 或 `Killed`

**解決方案**:
- 增加系統虛擬記憶體
- 或在 config.py 中減少數據規模
- 或在本地機器上運行而非遠程伺服器

### 5. 數據太舊

**症狀**: 結果不準確，或日期只到 2014 年

**解決方案**:
```bash
# 刪除舊數據
rm data/features.csv

# 重新運行（會自動下載最新數據）
python main.py
```

## 版本升級

檢查是否有新版本：

```bash
# 拉取最新代碼
git pull origin main

# 更新依賴
pip install -r requirements.txt --upgrade
```

## 卸載

如果要完全移除項目：

```bash
# 刪除虛擬環境
rm -rf venv

# 刪除項目目錄
cd ..
rm -rf fx_forecast
```

## 性能優化

### 加快運行速度

```python
# 在 config.py 中調整數據範圍
DATA_CONFIG = {
    'start_date': '2022-01-01',  # 使用更短的時間段
}
```

### 減少記憶體使用

```python
# 在 config.py 中調整參數
GB_CONFIG = {
    'n_estimators': 50,  # 減少樹的數量
}
```

## 支持的平台

- ✅ macOS 10.14+
- ✅ Linux (Ubuntu 18.04+, CentOS 7+)
- ✅ Windows 10/11 (需要 WSL 或 PowerShell)

## 技術支持

如遇問題，請檢查：
1. Python 版本是否 3.8+
2. 虛擬環境是否已激活
3. 依賴包是否完整安裝
4. 網路連接是否正常
5. 磁碟空間是否充足 (> 500MB)

## 下一步

安裝完成後，查看：
- `QUICK_START.md` - 快速上手指南
- `README.md` - 完整文檔
- `main.py` - 程式碼示例

祝你使用愉快！
