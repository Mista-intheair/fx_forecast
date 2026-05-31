#!/bin/bash

# USD/TWD 匯率預測系統啟動腳本

set -e

echo "================================"
echo "美元/台幣匯率預測系統"
echo "================================"

# 檢查 Python
if ! command -v python3 &> /dev/null; then
    echo "錯誤: 找不到 Python 3"
    exit 1
fi

echo "Python 版本: $(python3 --version)"

# 檢查並創建虛擬環境
if [ ! -d "venv" ]; then
    echo "創建虛擬環境..."
    python3 -m venv venv
fi

# 激活虛擬環境
source venv/bin/activate

echo "虛擬環境已激活"

# 安裝依賴
if ! python3 -c "import pandas" 2>/dev/null; then
    echo "安裝依賴包..."
    pip install -q -r requirements.txt
    echo "依賴包已安裝"
fi

# 運行主程序
echo ""
echo "啟動程序..."
echo ""

python3 main.py

echo ""
echo "================================"
echo "完成！結果已保存到 results/ 目錄"
echo "================================"
