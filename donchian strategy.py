import pandas as pd
import numpy as np
from typing import Tuple

# -------------------------- 依赖说明 --------------------------
# 仅需基础数据分析库，安装命令：pip install pandas numpy
# ----------------------------------------------------------------

def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    计算ATR（平均真实波动），用于动态止损，海龟法则的经典风控指标
    """
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def intra_day_donchian_strategy(
    df: pd.DataFrame,
    lookback_period: int = 30,  # 初始观察期：默认30分钟（对应30个1min K线）
    vol_filter_ratio: float = 1.2,  # 成交量过滤：突破时成交量需超过均量的1.2倍
    stop_loss_atr_ratio: float = 1.5  # 止损倍数：1.5倍ATR
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    日内唐奇安通道突破策略（海龟法则日内版）
    :param df: 日内数据，必须包含列：datetime, open, high, low, close, volume, date（日期，用来按天分组）
    :return: 带信号的K线数据，交易记录
    """
    # 初始化结果列
    df['signal'] = 0  # 1=做多, -1=做空, 0=无信号
    df['position'] = 0  # 当前持仓: 1=多, -1=空, 0=空仓
    df['stop_loss'] = np.nan  # 当前止损位
    
    trades = []  # 记录每一笔交易
    dates = df['date'].unique()  # 按天处理，每天重新计算通道
    
    for date in dates:
        day_data = df[df['date'] == date].copy()
        day_data = day_data.sort_values('datetime').reset_index(drop=True)
        
        # 1. 拆分观察期和交易期
        if len(day_data) < lookback_period + 10:
            # 当天数据不足，跳过
            continue
        
        lookback_data = day_data.iloc[:lookback_period]
        trade_data = day_data.iloc[lookback_period:].reset_index(drop=True)
        
        # 2. 计算初始通道
        upper_channel = lookback_data['high'].max()  # 通道上轨：观察期最高
        lower_channel = lookback_data['low'].min()   # 通道下轨：观察期最低
        avg_vol = lookback_data['volume'].mean()     # 观察期平均成交量，用来过滤假突破
        
        # 3. 计算ATR，用来做止损
        day_data['atr'] = calculate_atr(day_data['high'], day_data['low'], day_data['close'])
        current_atr = day_data['atr'].iloc[-1]
        
        # 4. 遍历交易期的K线，执行策略
        position = 0  # 当天初始空仓
        entry_price = 0
        stop_loss = 0
        
        for i in range(len(trade_data)):
            bar = trade_data.iloc[i]
            bar_time = bar['datetime']
            current_high = bar['high']
            current_low = bar['low']
            current_close = bar['close']
            current_vol = bar['volume']
            
            # ---------------- 收盘强制平仓：日内策略不隔夜 ----------------
            if i == len(trade_data) - 1:
                if position != 0:
                    # 最后一根bar，平仓
                    exit_price = current_close
                    profit = (exit_price - entry_price) * position
                    trades.append({
                        'date': date,
                        'direction': position,
                        'entry_time': entry_time,
                        'entry_price': entry_price,
                        'exit_time': bar_time,
                        'exit_price': exit_price,
                        'profit': profit,
                        'atr': current_atr
                    })
                    position = 0
                break
            
            # ---------------- 持仓状态：检查止损，更新移动止损 ----------------
            if position != 0:
                # 检查是否触发止损
                if position == 1:  # 多头持仓
                    if current_low <= stop_loss:
                        # 触发止损，平仓
                        exit_price = stop_loss
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit,
                            'atr': current_atr
                        })
                        position = 0
                    else:
                        # 移动止损：跟着价格上移止损位
                        new_stop = current_close - current_atr * stop_loss_atr_ratio
                        if new_stop > stop_loss:
                            stop_loss = new_stop
                
                else:  # 空头持仓
                    if current_high >= stop_loss:
                        # 触发止损，平仓
                        exit_price = stop_loss
                        profit = (exit_price - entry_price) * position
                        trades.append({
                            'date': date,
                            'direction': position,
                            'entry_time': entry_time,
                            'entry_price': entry_price,
                            'exit_time': bar_time,
                            'exit_price': exit_price,
                            'profit': profit,
                            'atr': current_atr
                        })
                        position = 0
                    else:
                        # 移动止损：跟着价格下移止损位
                        new_stop = current_close + current_atr * stop_loss_atr_ratio
                        if new_stop < stop_loss:
                            stop_loss = new_stop
                
                # 更新持仓状态到结果里
                idx = df[(df['date'] == date) & (df['datetime'] == bar_time)].index
                df.loc[idx, 'position'] = position
                df.loc[idx, 'stop_loss'] = stop_loss
                continue
            
            # ---------------- 空仓状态：检查突破信号 ----------------
            # 多头突破：突破上轨，且成交量达标
            if current_close > upper_channel and current_vol >= avg_vol * vol_filter_ratio:
                # 入场做多
                position = 1
                entry_price = current_close
                entry_time = bar_time
                # 初始止损：设在通道下轨，或者1.5倍ATR
                stop_loss = min(lower_channel, entry_price - current_atr * stop_loss_atr_ratio)
                
                # 记录信号
                idx = df[(df['date'] == date) & (df['datetime'] == bar_time)].index
                df.loc[idx, 'signal'] = 1
                df.loc[idx, 'position'] = 1
                df.loc[idx, 'stop_loss'] = stop_loss
                continue
            
            # 空头突破：跌破下轨，且成交量达标
            if current_close < lower_channel and current_vol >= avg_vol * vol_filter_ratio:
                # 入场做空
                position = -1
                entry_price = current_close
                entry_time = bar_time
                # 初始止损：设在通道上轨
                stop_loss = max(upper_channel, entry_price + current_atr * stop_loss_atr_ratio)
                
                # 记录信号
                idx = df[(df['date'] == date) & (df['datetime'] == bar_time)].index
                df.loc[idx, 'signal'] = -1
                df.loc[idx, 'position'] = -1
                df.loc[idx, 'stop_loss'] = stop_loss
                continue
    
    # 整理交易记录
    trades_df = pd.DataFrame(trades)
    return df, trades_df


# -------------------------- 测试：用模拟的两日数据（和你提供的走势一致） ----------------
if __name__ == "__main__":
    # 生成模拟的两日1分钟K线数据，和你的图走势完全对齐
    np.random.seed(42)  # 固定随机种子，结果可复现
    
    # 第一天：Day2 震荡上行（蓝线）
    day1_time = pd.date_range('2024-04-01 09:00:00', '2024-04-01 14:59:00', freq='1min')
    n1 = len(day1_time)
    # 前30分钟震荡
    day1_price = np.cumsum(np.random.randn(n1) * 1.5) + 5000
    day1_price[:30] = day1_price[:30] - day1_price[29] + 5000
    # 后面上涨
    day1_price[30:] = day1_price[30:] + np.linspace(0, 30, n1-30)
    day1_vol = np.random.randint(100, 500, n1)
    day1_vol[35] = day1_vol[:30].mean() * 1.3  # 突破的时候成交量放大
    
    # 第二天：Day1 震荡下行（黄线）
    day2_time = pd.date_range('2024-04-02 09:00:00', '2024-04-02 14:59:00', freq='1min')
    n2 = len(day2_time)
    day2_price = np.cumsum(np.random.randn(n2) * 1.5) + 5000
    # 前40分钟震荡
    day2_price[:40] = day2_price[:40] - day2_price[39] + 4990
    # 后面下跌
    day2_price[40:] = day2_price[40:] - np.linspace(0, 40, n2-40)
    day2_vol = np.random.randint(100, 500, n2)
    day2_vol[42] = day2_vol[:40].mean() * 1.25  # 突破的时候成交量放大
    
    # 合并成DataFrame
    data = []
    for t, p, v in zip(day1_time, day1_price, day1_vol):
        data.append({
            'datetime': t,
            'date': t.date(),
            'open': p,
            'high': p + 0.5,
            'low': p - 0.5,
            'close': p,
            'volume': v
        })
    for t, p, v in zip(day2_time, day2_price, day2_vol):
        data.append({
            'datetime': t,
            'date': t.date(),
            'open': p,
            'high': p + 0.5,
            'low': p - 0.5,
            'close': p,
            'volume': v
        })
    df = pd.DataFrame(data)
    
    # 运行策略
    result_df, trades_df = intra_day_donchian_strategy(df)
    
    # 输出回测结果
    print("="*50)
    print("日内唐奇安通道突破策略 回测结果")
    print("="*50)
    print(f"测试周期: 2个交易日")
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
