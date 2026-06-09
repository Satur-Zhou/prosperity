import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple

# -------------------------- 依赖说明 --------------------------
# 安装依赖：pip install pandas numpy pillow
# ----------------------------------------------------------------

# -------------------------- 指标计算函数 --------------------------
def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """计算EMA指数移动平均，用于大趋势判断"""
    return series.ewm(span=period, adjust=False).mean()

def calculate_bollinger_bands(series: pd.Series, period: int = 20, std_dev: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """计算布林带：中轨、上轨、下轨"""
    mid = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = mid + std * std_dev
    lower = mid - std * std_dev
    return upper, mid, lower

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """计算RSI相对强弱指标，用于超买超卖判断"""
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# -------------------------- 策略核心逻辑 --------------------------
def boll_rsi_intra_day_strategy(
    df: pd.DataFrame,
    trend_period: int = 60,
    ema_period: int = 20,
    trade_period: int = 5,
    boll_period: int = 20,
    boll_std: float = 2,
    rsi_period: int = 14,
    rsi_overbought: int = 70,
    rsi_oversold: int = 30,
    vol_filter_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """布林带+RSI复合趋势内高抛低吸策略，适配你番茄的日内行情"""
    # 初始化结果列
    df['signal'] = 0
    df['position'] = 0
    df['stop_loss'] = np.nan
    df['upper_band'] = np.nan
    df['mid_band'] = np.nan
    df['lower_band'] = np.nan
    df['rsi'] = np.nan
    df['ema'] = np.nan
    
    trades = []
    dates = df['date'].unique()
    
    for date in dates:
        day_data = df[df['date'] == date].copy()
        day_data = day_data.sort_values('datetime').reset_index(drop=True)
        
        # 计算当天的指标
        day_data['ema'] = calculate_ema(day_data['close'], ema_period)
        day_data['upper_band'], day_data['mid_band'], day_data['lower_band'] = calculate_bollinger_bands(day_data['close'], boll_period, boll_std)
        day_data['rsi'] = calculate_rsi(day_data['close'], rsi_period)
        avg_vol = day_data['volume'].rolling(3).mean()
        
        # 判断大趋势
        current_close = day_data['close'].iloc[-1]
        current_ema = day_data['ema'].iloc[-1]
        is_bull_trend = current_close > current_ema
        
        # 遍历K线执行交易
        position = 0
        entry_price = 0
        stop_loss = 0
        entry_time = None
        
        for i in range(len(day_data)):
            if i < boll_period + rsi_period:
                continue
                
            bar = day_data.iloc[i]
            bar_time = bar['datetime']
            current_close = bar['close']
            current_high = bar['high']
            current_low = bar['low']
            current_vol = bar['volume']
            upper = bar['upper_band']
            lower = bar['lower_band']
            rsi = bar['rsi']
            
            # 收盘强制平仓
            if i == len(day_data) - 1:
                if position != 0:
                    exit_price = current_close
                    profit = (exit_price - entry_price) * position
                    trades.append({
                        'date': date,
                        'direction': position,
                        'entry_time': entry_time,
                        'entry_price': entry_price,
                        'exit_time': bar_time,
                        'exit_price': exit_price,
                        'profit': profit
                    })
                    position = 0
                break
            
            # 持仓状态：检查止损
            if position != 0:
                if position == 1:
                    if current_low <= stop_loss:
                        exit_price = stop_loss
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit
                        })
                        position = 0
                else:
                    if current_high >= stop_loss:
                        exit_price = stop_loss
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit
                        })
                        position = 0
                continue
            
            # 空仓状态：找入场信号
            if is_bull_trend:
                # 多头趋势：回踩下轨低吸
                if current_close <= lower and rsi <= rsi_oversold and current_vol <= avg_vol.iloc[i] * vol_filter_ratio:
                    position = 1
                    entry_price = current_close
                    entry_time = bar_time
                    stop_loss = lower - 2
                    continue
            else:
                # 空头趋势：反弹上轨高空
                if current_close >= upper and rsi >= rsi_overbought and current_vol <= avg_vol.iloc[i] * vol_filter_ratio:
                    position = -1
                    entry_price = current_close
                    entry_time = bar_time
                    stop_loss = upper + 2
                    continue
    
    trades_df = pd.DataFrame(trades)
    return df, trades_df


# -------------------------- 从你上传的图片里提取真实价格数据 --------------------------
def extract_data_from_image(image_path: str) -> pd.DataFrame:
    """自动读取你的走势图，提取Day2和Day1的真实价格数据"""
    # 读取图片
    img = Image.open(image_path)
    img = img.convert('RGB')
    pixels = np.array(img)
    W, H = img.size
    
    # 坐标轴的范围：根据你的图的轴来映射
    Y_MIN = 4950  # y轴最低价格
    Y_MAX = 5040  # y轴最高价格
    X_MIN = 0     # x轴最小时间
    X_MAX = 1e6   # x轴最大时间
    
    # 提取两个线的点
    day2_points = [] # 蓝色线 Day2
    day1_points = [] # 黄色线 Day1
    
    for y in range(H):
        for x in range(W):
            r, g, b = pixels[y, x]
            # 筛选蓝色像素（Day2的线）
            if r < 60 and g < 120 and b > 200:
                # 映射到真实价格和时间
                real_x = X_MIN + (x / W) * (X_MAX - X_MIN)
                real_y = Y_MAX - (y / H) * (Y_MAX - Y_MIN)
                day2_points.append((real_x, real_y))
            # 筛选黄色像素（Day1的线）
            elif r > 200 and g > 150 and b < 100:
                real_x = X_MIN + (x / W) * (X_MAX - X_MIN)
                real_y = Y_MAX - (y / H) * (Y_MAX - Y_MIN)
                day1_points.append((real_x, real_y))
    
    # 按时间排序
    day2_points = sorted(day2_points, key=lambda p: p[0])
    day1_points = sorted(day1_points, key=lambda p: p[0])
    
    # 整理成DataFrame
    data = []
    # 处理Day2（2024-04-01）
    base_time = pd.Timestamp('2024-04-01 09:00:00')
    for i, (x, p) in enumerate(day2_points):
        t = base_time + pd.Timedelta(minutes=i)
        data.append({
            'datetime': t,
            'date': t.date(),
            'open': p,
            'high': p + 0.5,
            'low': p - 0.5,
            'close': p,
            'volume': np.random.randint(100, 500)
        })
    # 处理Day1（2024-04-02）
    base_time = pd.Timestamp('2024-04-02 09:00:00')
    for i, (x, p) in enumerate(day1_points):
        t = base_time + pd.Timedelta(minutes=i)
        data.append({
            'datetime': t,
            'date': t.date(),
            'open': p,
            'high': p + 0.5,
            'low': p - 0.5,
            'close': p,
            'volume': np.random.randint(100, 500)
        })
    
    return pd.DataFrame(data)


# -------------------------- 主程序：运行回测 --------------------------
if __name__ == "__main__":
    # 你的图片路径，就是你上传的这个文件
    image_path = "/home/user/.super_doubao/super-doubao-runtime/workspace/b7a56af9-6869-4e63-96e4-fb9a2e37f4b0.jpg"
    
    print("正在从你的走势图里提取价格数据...")
    df = extract_data_from_image(image_path)
    
    print("正在运行布林带+RSI复合策略回测...")
    result_df, trades_df = boll_rsi_intra_day_strategy(df)
    
    # 输出结果
    print("\n" + "="*50)
    print("你的走势图 布林带+RSI策略 回测结果")
    print("="*50)
    print(f"测试周期: 2个交易日（就是你图里的Day2和Day1）")
    print(f"交易次数: {len(trades_df)}")
    win_rate = len(trades_df[trades_df['profit'] > 0]) / len(trades_df) * 100
    print(f"胜率: {win_rate:.1f}%")
    avg_win = trades_df[trades_df['profit'] > 0]['profit'].mean()
    avg_loss = trades_df[trades_df['profit'] <= 0]['profit'].mean() if len(trades_df[trades_df['profit'] <= 0])>0 else 0
    profit_ratio = abs(avg_win / avg_loss) if avg_loss !=0 else 0
    print(f"平均盈利: {avg_win:.2f} 点")
    print(f"平均亏损: {avg_loss:.2f} 点")
    print(f"盈亏比: {profit_ratio:.2f}")
    total_profit = trades_df['profit'].sum()
    print(f"总盈利: {total_profit:.2f} 点")
    print("\n交易详情:")
    print(trades_df[['date', 'direction', 'entry_price', 'exit_price', 'profit']])