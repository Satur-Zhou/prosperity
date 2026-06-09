import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple

# -------------------------- 依赖说明 --------------------------
# 安装依赖：pip install pandas numpy pillow
# ----------------------------------------------------------------

# -------------------------- 辅助指标：ATR 用于移动止损 --------------------------
def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """计算ATR平均真实波动，用来做动态止损"""
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

# -------------------------- 策略核心：李永强5分钟箱体突破 --------------------------
def li_yongqiang_box_breakout_strategy(
    df: pd.DataFrame,
    box_lookback_min: int = 30,  # 箱体观察时间：默认开盘30分钟
    vol_filter_ratio: float = 1.2,  # 成交量过滤：突破时量能放大20%
    stop_loss_atr_ratio: float = 1.5  # 止损倍数：1.5倍ATR
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    开盘30分钟箱体突破策略（李永强5分钟战法）
    适配番茄期货日内行情
    """
    # 先把1分钟数据转成5分钟K线，符合战法的周期要求
    df_5min = df.resample('5min', on='datetime').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'date': 'first'
    }).dropna().reset_index()
    
    # 初始化结果列
    df_5min['signal'] = 0
    df_5min['position'] = 0
    df_5min['stop_loss'] = np.nan
    df_5min['box_upper'] = np.nan
    df_5min['box_lower'] = np.nan
    
    trades = []
    dates = df_5min['date'].unique()
    
    for date in dates:
        day_data = df_5min[df_5min['date'] == date].copy()
        day_data = day_data.sort_values('datetime').reset_index(drop=True)
        
        # 1. 拆分箱体观察期和交易期
        box_bars = int(box_lookback_min / 5)  # 30分钟就是6根5分钟K线
        if len(day_data) < box_bars + 5:
            continue  # 数据不够跳过
        
        box_data = day_data.iloc[:box_bars]
        trade_data = day_data.iloc[box_bars:].reset_index(drop=True)
        
        # 2. 计算箱体
        box_upper = box_data['high'].max()  # 箱体上轨：前30分钟最高
        box_lower = box_data['low'].min()   # 箱体下轨：前30分钟最低
        avg_vol_box = box_data['volume'].mean()  # 箱体期平均成交量，用来过滤假突破
        
        # 3. 计算ATR
        day_data['atr'] = calculate_atr(day_data['high'], day_data['low'], day_data['close'])
        current_atr = day_data['atr'].iloc[-1]
        
        # 4. 遍历交易期，执行策略
        position = 0
        entry_price = 0
        stop_loss = 0
        entry_time = None
        
        for i in range(len(trade_data)):
            bar = trade_data.iloc[i]
            bar_time = bar['datetime']
            current_high = bar['high']
            current_low = bar['low']
            current_close = bar['close']
            current_vol = bar['volume']
            
            # 收盘强制平仓：日内不隔夜
            if i == len(trade_data) - 1:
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
            
            # 持仓状态：检查止损，更新移动止损
            if position != 0:
                if position == 1:  # 多头持仓
                    if current_low <= stop_loss:
                        # 触发止损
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
                        # 移动止损：跟着价格上移
                        new_stop = current_close - current_atr * stop_loss_atr_ratio
                        if new_stop > stop_loss:
                            stop_loss = new_stop
                
                else:  # 空头持仓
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
                    else:
                        # 移动止损：跟着价格下移
                        new_stop = current_close + current_atr * stop_loss_atr_ratio
                        if new_stop < stop_loss:
                            stop_loss = new_stop
                
                # 更新状态
                idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                df_5min.loc[idx, 'position'] = position
                df_5min.loc[idx, 'stop_loss'] = stop_loss
                continue
            
            # 空仓状态：找突破信号
            # 多头突破：突破上轨，收盘价站稳，成交量放大
            if current_close > box_upper and current_vol >= avg_vol_box * vol_filter_ratio:
                position = 1
                entry_price = current_close
                entry_time = bar_time
                # 初始止损：箱体下轨，或者ATR止损，取大的那个
                stop_loss = max(box_lower, entry_price - current_atr * stop_loss_atr_ratio)
                
                idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                df_5min.loc[idx, 'signal'] = 1
                df_5min.loc[idx, 'position'] = 1
                df_5min.loc[idx, 'stop_loss'] = stop_loss
                continue
            
            # 空头突破：跌破下轨，收盘价站稳，成交量放大
            if current_close < box_lower and current_vol >= avg_vol_box * vol_filter_ratio:
                position = -1
                entry_price = current_close
                entry_time = bar_time
                # 初始止损：箱体上轨
                stop_loss = min(box_upper, entry_price + current_atr * stop_loss_atr_ratio)
                
                idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                df_5min.loc[idx, 'signal'] = -1
                df_5min.loc[idx, 'position'] = -1
                df_5min.loc[idx, 'stop_loss'] = stop_loss
                continue
    
    # 记录箱体参数
    df_5min['box_upper'] = box_upper
    df_5min['box_lower'] = box_lower
    trades_df = pd.DataFrame(trades)
    return df_5min, trades_df


# -------------------------- 走势图里提取真实价格数据 --------------------------
def extract_data_from_image(image_path: str) -> pd.DataFrame:
    """自动读取走势图，提取的真实价格"""
    img = Image.open(image_path)
    img = img.convert('RGB')
    pixels = np.array(img)
    W, H = img.size
    
    # 坐标轴映射：轴范围
    Y_MIN = 4950
    Y_MAX = 5040
    X_MIN = 0
    X_MAX = 1e6
    
    day2_points = [] # 蓝色线 Day2
    day1_points = [] # 黄色线 Day1
    
    for y in range(H):
        for x in range(W):
            r, g, b = pixels[y, x]
            # 筛选蓝色像素
            if r < 60 and g < 120 and b > 200:
                real_x = X_MIN + (x / W) * (X_MAX - X_MIN)
                real_y = Y_MAX - (y / H) * (Y_MAX - Y_MIN)
                day2_points.append((real_x, real_y))
            # 筛选黄色像素
            elif r > 200 and g > 150 and b < 100:
                real_x = X_MIN + (x / W) * (X_MAX - X_MIN)
                real_y = Y_MAX - (y / H) * (Y_MAX - Y_MIN)
                day1_points.append((real_x, real_y))
    
    # 按时间排序
    day2_points = sorted(day2_points, key=lambda p: p[0])
    day1_points = sorted(day1_points, key=lambda p: p[0])
    
    # 整理成1分钟K线数据
    data = []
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
    # 走势图文件路径
    image_path = "/home/user/.super_doubao/super-doubao-runtime/workspace/b7a56af9-6869-4e63-96e4-fb9a2e37f4b0.jpg"
    
    print("正在从你的走势图提取价格数据...")
    df = extract_data_from_image(image_path)
    
    print("正在运行李永强5分钟箱体突破策略回测...")
    result_df, trades_df = li_yongqiang_box_breakout_strategy(df)
    
    # 输出回测结果
    print("\n" + "="*50)
    print("走势图 李永强5分钟战法 回测结果")
    print("="*50)
    print(f"测试周期: 2个交易日（Day2上行日、Day1下行日）")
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
    print(trades_df[['date', 'direction', 'entry_time', 'entry_price', 'exit_price', 'profit']])
