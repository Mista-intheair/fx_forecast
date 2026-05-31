"""
调试脚本：测试 yfinance 下载
"""

import yfinance as yf
import pandas as pd
from datetime import datetime

print("=" * 70)
print("測試 yfinance 下載")
print("=" * 70)

# 測試美元/台幣
print("\n[1] 測試美元/台幣 (USDTWD=X)")
print("-" * 70)

try:
    data = yf.download('USDTWD=X', start='2024-01-01', end='2024-12-31', progress=False)
    print(f"✓ 下載成功")
    print(f"  數據類型: {type(data)}")
    print(f"  行數: {len(data)}")
    if isinstance(data, pd.DataFrame):
        print(f"  列: {list(data.columns)}")
        print(f"  Close 類型: {type(data['Close'])}")
        print(f"  Close 長度: {len(data['Close'])}")
        print(f"  前 3 行:\n{data.head(3)}")
    else:
        print(f"  數據形狀: {data.shape}")
        print(f"  前 3 行:\n{data.head(3)}")
except Exception as e:
    print(f"✗ 下載失敗: {e}")
    import traceback
    traceback.print_exc()

# 測試美元指數
print("\n[2] 測試美元指數 (^DXY)")
print("-" * 70)

try:
    data = yf.download('^DXY', start='2024-01-01', end='2024-12-31', progress=False)
    print(f"✓ 下載成功")
    print(f"  數據類型: {type(data)}")
    print(f"  行數: {len(data)}")
    if isinstance(data, pd.DataFrame):
        print(f"  列: {list(data.columns)}")
        print(f"  Close 類型: {type(data['Close'])}")
        print(f"  Close 長度: {len(data['Close'])}")
        print(f"  前 3 行:\n{data.head(3)}")
    else:
        print(f"  數據形狀: {data.shape}")
        print(f"  前 3 行:\n{data.head(3)}")
except Exception as e:
    print(f"✗ 下載失敗: {e}")
    import traceback
    traceback.print_exc()

# 測試使用更長的時間段（從 config.py）
print("\n[3] 測試更長時間段 (2014-01-01 至今)")
print("-" * 70)

try:
    end_date = datetime.now().strftime('%Y-%m-%d')
    data = yf.download('USDTWD=X', start='2014-01-01', end=end_date, progress=False)
    print(f"✓ 下載成功")
    print(f"  數據類型: {type(data)}")
    print(f"  行數: {len(data)}")
    if isinstance(data, pd.DataFrame):
        print(f"  Close 長度: {len(data['Close'])}")
        print(f"  日期範圍: {data.index[0]} 至 {data.index[-1]}")
    else:
        print(f"  日期範圍: {data.index[0]} 至 {data.index[-1]}")
except Exception as e:
    print(f"✗ 下載失敗: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("測試完成")
print("=" * 70)
