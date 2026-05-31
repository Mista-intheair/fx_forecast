"""
Data Management Module for FX Forecast
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from config import DATA_CONFIG, FEATURE_CONFIG
import os


class DataManager:
    """管理匯率、經濟指標等數據"""
    
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir
        self.usd_twd = None
        self.dxy = None
        self.features = None
        
    def download_price_data(self, start_date=None, end_date=None):
        """下載美元/台幣匯率和美元指數"""
        
        if start_date is None:
            start_date = DATA_CONFIG['start_date']
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
            
        print(f"下載數據：{start_date} 至 {end_date}")
        
        # 下載美元/台幣
        print("正在下載美元/台幣...")
        try:
            usd_twd_data = yf.download(
                DATA_CONFIG['usd_twd_ticker'],
                start=start_date,
                end=end_date,
                progress=False
            )
            
            # 驗證數據
            if usd_twd_data is None or usd_twd_data.empty:
                print(f"❌ 美元/台幣數據為空或 None")
                return False
            
            # 提取 Close 列（處理 MultiIndex 的情況）
            if isinstance(usd_twd_data, pd.DataFrame):
                if 'Close' in usd_twd_data.columns:
                    close_data = usd_twd_data['Close']
                    # 如果 Close 也是 DataFrame（MultiIndex），取第一列
                    if isinstance(close_data, pd.DataFrame):
                        close_data = close_data.iloc[:, 0]
                    self.usd_twd = close_data
                else:
                    # 沒有 Close 列，取第一個有數據的列
                    self.usd_twd = usd_twd_data.iloc[:, 0]
            else:
                self.usd_twd = usd_twd_data
            
            self.usd_twd.name = 'USD_TWD'
            print(f"✓ 下載美元/台幣成功：{len(self.usd_twd)} 筆數據")
            print(f"  範圍：{self.usd_twd.index[0]} 至 {self.usd_twd.index[-1]}")
            
        except Exception as e:
            print(f"❌ 下載美元/台幣失敗: {e}")
            import traceback
            traceback.print_exc()
            return False
            
        # 下載美元指數
        print("正在下載美元指數...")
        try:
            dxy_data = yf.download(
                DATA_CONFIG['dxy_ticker'],
                start=start_date,
                end=end_date,
                progress=False
            )
            
            # 驗證數據
            if dxy_data is None or dxy_data.empty:
                print(f"❌ 美元指數數據為空或 None，嘗試替代方案...")
                # 如果主要代碼不可用，嘗試替代
                print("  嘗試下載替代數據源...")
                return False
            
            # 提取 Close 列（處理 MultiIndex 的情況）
            if isinstance(dxy_data, pd.DataFrame):
                if 'Close' in dxy_data.columns:
                    close_data = dxy_data['Close']
                    # 如果 Close 也是 DataFrame（MultiIndex），取第一列
                    if isinstance(close_data, pd.DataFrame):
                        close_data = close_data.iloc[:, 0]
                    self.dxy = close_data
                else:
                    # 沒有 Close 列，取第一個有數據的列
                    self.dxy = dxy_data.iloc[:, 0]
            else:
                self.dxy = dxy_data
            
            self.dxy.name = 'DXY'
            print(f"✓ 下載美元指數成功：{len(self.dxy)} 筆數據")
            print(f"  範圍：{self.dxy.index[0]} 至 {self.dxy.index[-1]}")
            
        except Exception as e:
            print(f"❌ 下載美元指數失敗: {e}")
            import traceback
            traceback.print_exc()
            return False
            
        print("✓ 數據下載完成")
        return True
    
    def generate_features(self):
        """生成模型特徵"""
        
        # 驗證數據已下載
        if self.usd_twd is None or self.dxy is None:
            print("❌ 錯誤：請先下載數據")
            return False
        
        # 驗證數據類型
        if not isinstance(self.usd_twd, (pd.Series, pd.DataFrame)):
            print(f"❌ 錯誤：usd_twd 類型不正確 - {type(self.usd_twd)}")
            return False
        
        if not isinstance(self.dxy, (pd.Series, pd.DataFrame)):
            print(f"❌ 錯誤：dxy 類型不正確 - {type(self.dxy)}")
            return False
        
        # 驗證數據不為空
        if len(self.usd_twd) == 0:
            print("❌ 錯誤：usd_twd 數據為空")
            return False
        
        if len(self.dxy) == 0:
            print("❌ 錯誤：dxy 數據為空")
            return False
        
        try:
            # 創建 DataFrame，明確指定索引
            df = pd.DataFrame({
                'usd_twd': self.usd_twd,
                'dxy': self.dxy
            })
            
            # 驗證 DataFrame 不為空
            if df.empty:
                print("❌ 錯誤：合併後的 DataFrame 為空")
                return False
            
            # 刪除 NaN 值
            df = df.dropna()
            
            if df.empty:
                print("❌ 錯誤：刪除 NaN 後 DataFrame 為空")
                return False
            
            # 目標變數：下期匯率變化
            df['y'] = df['usd_twd'].pct_change().shift(-1)
            
            # 特徵1：美元/台幣回報
            df['usd_twd_ret'] = df['usd_twd'].pct_change(
                periods=FEATURE_CONFIG['rate_diff_window']
            )
            
            # 特徵2：美元指數回報
            df['dxy_ret'] = df['dxy'].pct_change(
                periods=FEATURE_CONFIG['dxy_return_window']
            )
            
            # 特徵3：波動率（代理風險情緒）
            df['volatility'] = df['usd_twd'].pct_change().rolling(
                window=FEATURE_CONFIG['risk_sentiment_window']
            ).std()
            
            # 特徵4：價格動量
            df['price_momentum'] = df['usd_twd'].rolling(
                window=FEATURE_CONFIG['foreign_flow_window']
            ).mean() - df['usd_twd'].shift(FEATURE_CONFIG['foreign_flow_window'])
            
            # 特徵5：均值回歸信號
            ma_20 = df['usd_twd'].rolling(window=20).mean()
            df['mean_reversion'] = (df['usd_twd'] - ma_20) / ma_20
            
            # 特徵6：DXY 與 USD/TWD 相關性
            df['dxy_correlation'] = df['dxy_ret'].rolling(window=20).corr(df['usd_twd_ret'])
            
            # 刪除 NaN 值
            df = df.dropna()
            
            if df.empty:
                print("❌ 錯誤：特徵生成後 DataFrame 為空")
                return False
            
            self.features = df
            print(f"✓ 特徵生成完成")
            print(f"  樣本數：{len(df)}")
            print(f"  特徵數：{len(df.columns)-2}")
            print(f"  日期範圍：{df.index[0]} 至 {df.index[-1]}")
            
            return True
            
        except Exception as e:
            print(f"❌ 特徵生成失敗: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_features_for_modeling(self):
        """獲取用於建模的特徵"""
        if self.features is None:
            return None
            
        feature_cols = [
            'usd_twd_ret', 'dxy_ret', 'volatility',
            'price_momentum', 'mean_reversion', 'dxy_correlation'
        ]
        
        X = self.features[feature_cols]
        y = self.features['y']
        
        return X, y
    
    def save_features(self, filepath=None):
        """保存特徵到 CSV"""
        if self.features is None:
            print("錯誤：沒有特徵數據")
            return False
            
        if filepath is None:
            filepath = os.path.join(self.data_dir, 'features.csv')
            
        os.makedirs(self.data_dir, exist_ok=True)
        self.features.to_csv(filepath)
        print(f"特徵已保存至 {filepath}")
        return True
    
    def load_features(self, filepath=None):
        """從 CSV 加載特徵"""
        if filepath is None:
            filepath = os.path.join(self.data_dir, 'features.csv')
            
        try:
            self.features = pd.read_csv(filepath, index_col=0, parse_dates=True)
            print(f"特徵已從 {filepath} 加載")
            return True
        except FileNotFoundError:
            print(f"錯誤：找不到文件 {filepath}")
            return False


if __name__ == '__main__':
    # 測試數據管理
    dm = DataManager()
    dm.download_price_data()
    dm.generate_features()
    dm.save_features()
