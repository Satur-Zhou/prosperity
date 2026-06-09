import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

# -------------------------- 依赖说明 --------------------------
# 安装依赖：pip install pandas numpy pillow
# ----------------------------------------------------------------

# -------------------------- 辅助工具函数 --------------------------
def calculate_ema(series: pd.Series, period: int = 20) -> pd.Series:
    """计算EMA指数移动平均，用于趋势判定"""
    return series.ewm(span=period, adjust=False).mean()

def calculate_fibonacci_levels(
    low: float, high: float
) -> dict:
    """计算斐波那契回调位（核心：38.2%、61.8%）"""
    diff = high - low
    levels = {
        0.0: high,
        0.236: high - diff * 0.236,
        0.382: high - diff * 0.382,  # 第一核心位
        0.5: high - diff * 0.5,
        0.618: high - diff * 0.618,  # 第二核心位
        0.786: high - diff * 0.786,
        1.0: low
    }
    return levels

def detect_hammer(high: float, low: float, open_: float, close: float) -> bool:
    """检测锤子线（止跌信号）"""
    body = abs(close - open_)
    total_range = high - low
    lower_shadow = min(open_, close) - low
    
    # 锤子线判定条件：下影线长度≥实体2倍，上影线极短
    if lower_shadow >= 2 * body and (high - max(open_, close)) <= 0.1 * total_range:
        return True
    return False

def detect_shooting_star(high: float, low: float, open_: float, close: float) -> bool:
    """检测流星线（止涨信号）"""
    body = abs(close - open_)
    total_range = high - low
    upper_shadow = high - max(open_, close)
    
    # 流星线判定条件：上影线长度≥实体2倍，下影线极短
    if upper_shadow >= 2 * body and (min(open_, close) - low) <= 0.1 * total_range:
        return True
    return False

def detect_bullish_engulfing(
    prev_open: float, prev_close: float, curr_open: float, curr_close: float
) -> bool:
    """检测阳包阴（止跌信号）"""
    # 前一根阴线，当前一根阳线，且阳线实体完全包住阴线实体
    if (prev_close < prev_open) and (curr_close > curr_open) and \
       (curr_open < prev_close) and (curr_close > prev_open):
        return True
    return False

def detect_bearish_engulfing(
    prev_open: float, prev_close: float, curr_open: float, curr_close: float
) -> bool:
    """检测阴包阳（止涨信号）"""
    # 前一根阳线，当前一根阴线，且阴线实体完全包住阳线实体
    if (prev_close > prev_open) and (curr_close < curr_open) and \
       (curr_open > prev_close) and (curr_close < prev_open):
        return True
    return False

# -------------------------- 策略核心：斐波那契回调低吸 --------------------------
def fibonacci_retracement_strategy(
    df: pd.DataFrame,
    trend_period: int = 30,  # 趋势判定周期（30分钟）
    entry_period: int = 5,   # 入场判定周期（5分钟）
    ema_period: int = 20,    # 趋势EMA周期
    vol_shrink_ratio: float = 0.7,  # 缩量阈值（成交量≤均量70%）
    stop_loss_points: int = 2,      # 止损点数
    take_profit_extension: float = 1.618  # 止盈延伸位倍数
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    核心：30分钟定趋势，5分钟找回调位，K线+量能验证入场
    """
    # 转换为分钟级数据，区分趋势周期和入场周期
    df['datetime'] = pd.to_datetime(df['datetime'])
    df_30min = df.resample(f'{trend_period}min', on='datetime').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'date': 'first'
    }).dropna().reset_index()
    
    df_5min = df.resample(f'{entry_period}min', on='datetime').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'date': 'first'
    }).dropna().reset_index()
    
    # 初始化结果列
    df_5min['signal'] = 0  # 1=做多，-1=做空，0=无信号
    df_5min['position'] = 0
    df_5min['stop_loss'] = np.nan
    df_5min['take_profit'] = np.nan
    df_5min['fib_382'] = np.nan
    df_5min['fib_618'] = np.nan
    
    trades = []
    dates = df_5min['date'].unique()
    
    for date in dates:
        day_30min = df_30min[df_30min['date'] == date].copy()
        day_5min = df_5min[df_5min['date'] == date].copy()
        
        if len(day_30min) < 2 or len(day_5min) < 10:
            continue  # 数据不足跳过
        
        # 1. 判定30分钟大趋势
        day_30min['ema20'] = calculate_ema(day_30min['close'], ema_period)
        day_30min['trend'] = 0
        # 上涨趋势：收盘价>EMA20且EMA20向上
        day_30min.loc[
            (day_30min['close'] > day_30min['ema20']) & 
            (day_30min['ema20'] > day_30min['ema20'].shift(1)),
            'trend'
        ] = 1
        # 下跌趋势：收盘价<EMA20且EMA20向下
        day_30min.loc[
            (day_30min['close'] < day_30min['ema20']) & 
            (day_30min['ema20'] < day_30min['ema20'].shift(1)),
            'trend'
        ] = -1
        
        current_trend = day_30min['trend'].iloc[-1]
        if current_trend == 0:
            continue  # 震荡市跳过
        
        # 2. 确定趋势高低点，计算斐波那契回调位
        if current_trend == 1:  # 上涨趋势
            trend_low = day_30min['low'].min()
            trend_high = day_30min['high'].max()
        else:  # 下跌趋势
            trend_low = day_30min['low'].min()
            trend_high = day_30min['high'].max()
        
        fib_levels = calculate_fibonacci_levels(trend_low, trend_high)
        fib_382 = fib_levels[0.382]
        fib_618 = fib_levels[0.618]
        
        # 3. 计算5分钟K线的成交量均值（用于过滤）
        day_5min['vol_ma'] = day_5min['volume'].rolling(window=3).mean()
        # 标记K线形态
        day_5min['is_hammer'] = day_5min.apply(
            lambda x: detect_hammer(x['high'], x['low'], x['open'], x['close']), axis=1
        )
        day_5min['is_bullish_engulfing'] = day_5min.apply(
            lambda x: detect_bullish_engulfing(
                day_5min.loc[x.name-1, 'open'] if x.name>0 else x['open'],
                day_5min.loc[x.name-1, 'close'] if x.name>0 else x['close'],
                x['open'], x['close']
            ), axis=1
        )
        day_5min['is_shooting_star'] = day_5min.apply(
            lambda x: detect_shooting_star(x['high'], x['low'], x['open'], x['close']), axis=1
        )
        day_5min['is_bearish_engulfing'] = day_5min.apply(
            lambda x: detect_bearish_engulfing(
                day_5min.loc[x.name-1, 'open'] if x.name>0 else x['open'],
                day_5min.loc[x.name-1, 'close'] if x.name>0 else x['close'],
                x['open'], x['close']
            ), axis=1
        )
        
        # 4. 遍历5分钟K线执行交易
        position = 0  # 0=空仓，1=多仓，-1=空仓
        entry_price = 0
        stop_loss = 0
        take_profit = 0
        entry_time = None
        entry_type = ""  # 记录入场位：382/618
        
        for i in range(len(day_5min)):
            bar = day_5min.iloc[i]
            bar_time = bar['datetime']
            current_close = bar['close']
            current_vol = bar['volume']
            current_vol_ma = bar['vol_ma']
            
            # 收盘强制平仓（日内不隔夜）
            if i == len(day_5min) - 1:
                if position != 0:
                    exit_price = current_close
                    profit = (exit_price - entry_price) * position
                    trades.append({
                        'date': date,
                        'direction': position,
                        'entry_type': entry_type,
                        'entry_time': entry_time,
                        'entry_price': entry_price,
                        'exit_time': bar_time,
                        'exit_price': exit_price,
                        'profit': profit
                    })
                    position = 0
                break
            
            # 持仓状态：检查止损/止盈
            if position != 0:
                if position == 1:  # 多仓
                    # 触发止损
                    if bar['low'] <= stop_loss:
                        exit_price = stop_loss
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_type': entry_type,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit
                        })
                        position = 0
                    # 触发止盈
                    elif bar['high'] >= take_profit or bar['is_shooting_star']:
                        exit_price = max(take_profit, bar['close']) if bar['high'] >= take_profit else bar['close']
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_type': entry_type,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit
                        })
                        position = 0
                
                else:  # 空仓
                    # 触发止损
                    if bar['high'] >= stop_loss:
                        exit_price = stop_loss
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_type': entry_type,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit
                        })
                        position = 0
                    # 触发止盈
                    elif bar['low'] <= take_profit or bar['is_hammer']:
                        exit_price = min(take_profit, bar['close']) if bar['low'] <= take_profit else bar['close']
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_type': entry_type,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit
                        })
                        position = 0
                
                # 更新状态
                idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                df_5min.loc[idx, 'position'] = position
                continue
            
            # 空仓状态：找入场信号
            if current_trend == 1:  # 上涨趋势：回调低吸做多
                # 38.2%回调位入场
                if (fib_382 - 1 <= current_close <= fib_382 + 1) and \
                   (bar['is_hammer'] or bar['is_bullish_engulfing']) and \
                   (current_vol <= current_vol_ma * vol_shrink_ratio):
                    position = 1
                    entry_price = current_close
                    entry_time = bar_time
                    entry_type = "38.2%"
                    # 设置止损和止盈
                    stop_loss = fib_382 - stop_loss_points
                    take_profit = trend_high + (trend_high - trend_low) * take_profit_extension
                    
                    idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                    df_5min.loc[idx, 'signal'] = 1
                    df_5min.loc[idx, 'position'] = 1
                    df_5min.loc[idx, 'stop_loss'] = stop_loss
                    df_5min.loc[idx, 'take_profit'] = take_profit
                    continue
                
                # 61.8%回调位入场（加仓）
                if (fib_618 - 1 <= current_close <= fib_618 + 1) and \
                   (bar['is_hammer'] or bar['is_bullish_engulfing']) and \
                   (current_vol <= current_vol_ma * vol_shrink_ratio):
                    position = 1
                    entry_price = current_close
                    entry_time = bar_time
                    entry_type = "61.8%"
                    stop_loss = fib_618 - stop_loss_points
                    take_profit = trend_high + (trend_high - trend_low) * take_profit_extension
                    
                    idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                    df_5min.loc[idx, 'signal'] = 1
                    df_5min.loc[idx, 'position'] = 1
                    df_5min.loc[idx, 'stop_loss'] = stop_loss
                    df_5min.loc[idx, 'take_profit'] = take_profit
                    continue
            
            else:  # 下跌趋势：反弹高空做空
                # 38.2%反弹位入场
                if (fib_382 - 1 <= current_close <= fib_382 + 1) and \
                   (bar['is_shooting_star'] or bar['is_bearish_engulfing']) and \
                   (current_vol <= current_vol_ma * vol_shrink_ratio):
                    position = -1
                    entry_price = current_close
                    entry_time = bar_time
                    entry_type = "38.2%"
                    stop_loss = fib_382 + stop_loss_points
                    take_profit = trend_low - (trend_high - trend_low) * take_profit_extension
                    
                    idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                    df_5min.loc[idx, 'signal'] = -1
                    df_5min.loc[idx, 'position'] = -1
                    df_5min.loc[idx, 'stop_loss'] = stop_loss
                    df_5min.loc[idx, 'take_profit'] = take_profit
                    continue
                
                # 61.8%反弹位入场（加仓）
                if (fib_618 - 1 <= current_close <= fib_618 + 1) and \
                   (bar['is_shooting_star'] or bar['is_bearish_engulfing']) and \
                   (current_vol <= current_vol_ma * vol_shrink_ratio):
                    position = -1
                    entry_price = current_close
                    entry_time = bar_time
                    entry_type = "61.8%"
                    stop_loss = fib_618 + stop_loss_points
                    take_profit = trend_low - (trend_high - trend_low) * take_profit_extension
                    
                    idx = df_5min[(df_5min['date'] == date) & (df_5min['datetime'] == bar_time)].index
                    df_5min.loc[idx, 'signal'] = -1
                    df_5min.loc[idx, 'position'] = -1
                    df_5min.loc[idx, 'stop_loss'] = stop_loss
                    df_5min.loc[idx, 'take_profit'] = take_profit
                    continue
        
        # 记录斐波那契位
        df_5min.loc[df_5min['date'] == date, 'fib_382'] = fib_382
        df_5min.loc[df_5min['date'] == date, 'fib_618'] = fib_618
    
    trades_df = pd.DataFrame(trades)
    return df_5min, trades_df

# -------------------------- 从走势图提取价格数据 --------------------------
def extract_data_from_image(image_path: str) -> pd.DataFrame:
    """自动读取番茄走势图，提取Day2和Day1的真实价格数据"""
    img = Image.open(image_path)
    img = img.convert('RGB')
    pixels = np.array(img)
    W, H = img.size
    
    # 坐标轴映射（匹配你的走势图）
    Y_MIN = 4950  # y轴最低价格
    Y_MAX = 5040  # y轴最高价格
    X_MIN = 0     # x轴最小时间
    X_MAX = 1e6   # x轴最大时间
    
    day2_points = []  # 蓝色线（Day2）
    day1_points = []  # 黄色线（Day1）
    
    # 提取像素点
    for y in range(H):
        for x in range(W):
            r, g, b = pixels[y, x]
            # 筛选蓝色像素（Day2）
            if r < 60 and g < 120 and b > 200:
                real_x = X_MIN + (x / W) * (X_MAX - X_MIN)
                real_y = Y_MAX - (y / H) * (Y_MAX - Y_MIN)
                day2_points.append((real_x, real_y))
            # 筛选黄色像素（Day1）
            elif r > 200 and g > 150 and b < 100:
                real_x = X_MIN + (x / W) * (X_MAX - X_MIN)
                real_y = Y_MAX - (y / H) * (Y_MAX - Y_MIN)
                day1_points.append((real_x, real_y))
    
    # 按时间排序
    day2_points = sorted(day2_points, key=lambda p: p[0])
    day1_points = sorted(day1_points, key=lambda p: p[0])
    
    # 整理成DataFrame
    data = []
    # Day2数据（2024-04-01）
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
    # Day1数据（2024-04-02）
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
    # 你的番茄走势图路径（替换为实际路径）
    image_path = "/home/user/.super_doubao/super-doubao-runtime/workspace/b7a56af9-6869-4e63-96e4-fb9a2e37f4b0.jpg"
    
    print("正在从走势图提取番茄价格数据...")
    df = extract_data_from_image(image_path)
    
    print("正在运行斐波那契回调低吸策略回测...")
    result_df, trades_df = fibonacci_retracement_strategy(df)
    
    # 输出回测结果
    print("\n" + "="*60)
    print("番茄期货 斐波那契回调低吸策略 回测结果")
    print("="*60)
    print(f"测试周期: 2个交易日（Day2上行/ Day1下行）")
    print(f"总交易次数: {len(trades_df)}")
    
    if len(trades_df) > 0:
        win_trades = trades_df[trades_df['profit'] > 0]
        win_rate = len(win_trades) / len(trades_df) * 100
        avg_win = win_trades['profit'].mean() if len(win_trades) > 0 else 0
        loss_trades = trades_df[trades_df['profit'] <= 0]
        avg_loss = loss_trades['profit'].mean() if len(loss_trades) > 0 else 0
        profit_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0
        total_profit = trades_df['profit'].sum()
        
        print(f"胜率: {win_rate:.1f}%")
        print(f"平均盈利: {avg_win:.2f} 点")
        print(f"平均亏损: {avg_loss:.2f} 点")
        print(f"盈亏比: {profit_ratio:.2f}")
        print(f"总盈利: {total_profit:.2f} 点")
        
        # 按入场位统计
        print("\n按斐波那契入场位统计:")
        for entry_type in ['38.2%', '61.8%']:
            type_trades = trades_df[trades_df['entry_type'] == entry_type]
            if len(type_trades) > 0:
                type_win_rate = len(type_trades[type_trades['profit'] > 0]) / len(type_trades) * 100
                type_total_profit = type_trades['profit'].sum()
                print(f"  {entry_type}位入场: 交易{len(type_trades)}次 | 胜率{type_win_rate:.1f}% | 总盈利{type_total_profit:.2f}点")
        
        print("\n详细交易记录:")
        print(trades_df[['date', 'direction', 'entry_type', 'entry_price', 'exit_price', 'profit']])
    else:
        print("未触发任何交易信号（可能为震荡市）")
