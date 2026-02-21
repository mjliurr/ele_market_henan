import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import ruptures as rpt
from statsmodels.regression.quantile_regression import QuantReg

# --- 环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
plt.rcParams['axes.unicode_minus'] = False


# ==========================================
# 第一部分：统计分析与计算函数
# ==========================================

def get_price_statistics(df, q_low_level=0.2, q_high_level=0.95):
    """计算价格分布特征和分位数边界"""
    prices = df['day_a_clearing_price'].dropna()
    mu, sigma = prices.mean(), prices.std()

    # 计算指定分位数
    q_low = prices.quantile(q_low_level)
    q_high = prices.quantile(q_high_level)

    return mu, sigma, q_low, q_high


def calculate_dynamic_bands(df, feature_cols, q_low=0.1, q_high=0.9):
    """使用分位数回归预测动态上下限"""
    # 过滤空值并取最近样本训练
    train_df = df.dropna(subset=['day_a_clearing_price']).tail(1000)
    X = train_df[feature_cols]
    y = train_df['day_a_clearing_price']

    # 拟合模型
    mod_high = QuantReg(y, X).fit(q=q_high)
    mod_low = QuantReg(y, X).fit(q=q_low)

    return mod_low, mod_high


def get_change_points(df, target_date, penalty=70):
    """利用PELT算法在净负荷序列中寻找物理变点"""
    day_df = df[df['date'] == target_date].copy().reset_index(drop=True)
    if day_df.empty:
        return []

    # 核心逻辑：监控净负荷的阶梯式跳变
    signal = day_df['net_load'].fillna(method='ffill').values
    algo = rpt.Pelt(model="l2").fit(signal)
    points = algo.predict(pen=penalty)

    return points


# ==========================================
# 第二部分：独立绘图函数
# ==========================================

def plot_price_distribution_analysis(prices, q_low, q_high):
    """函数1：绘制价格概率分布直方图"""
    plt.figure(figsize=(10, 6))
    sns.histplot(prices, kde=True, color='skyblue', stat="probability", label='价格分布')

    # 绘制分位数竖线
    plt.axvline(q_low, color='green', linestyle='--', linewidth=2, label=f'低位边界 (q=0.2): {q_low:.2f}')
    plt.axvline(q_high, color='red', linestyle='--', linewidth=2, label=f'高位边界 (q=0.95): {q_high:.2f}')

    plt.title('日前现货价格概率分布及置信区间分析', fontsize=14)
    plt.xlabel('价格 (RMB/MWh)')
    plt.ylabel('概率密度')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)



def plot_seven_day_signals(df, feature_cols, penalty):
    """单独绘图函数：展示最近7天的电价、动态区间及变点信号"""
    # 1. 截取最近 7 天的数据 (96 * 7 = 672 个点)
    recent_df = df.tail(672).copy().reset_index(drop=True)

    # 2. 计算动态区间 (使用全量数据训练模型，但只预测这7天)
    m_low, m_high = calculate_dynamic_bands(df, feature_cols)
    recent_df['lower_band'] = m_low.predict(recent_df[feature_cols])
    recent_df['upper_band'] = m_high.predict(recent_df[feature_cols])

    # 3. 计算这7天的变点
    # --- 新增：数据归一化处理 ---
    raw_signal = recent_df['net_load'].ffill().values
    # 将信号缩放到 0-1 之间，这样 penalty 才会生效
    signal_min = np.min(raw_signal)
    signal_max = np.max(raw_signal)
    norm_signal = (raw_signal - signal_min) / (signal_max - signal_min)

    # 使用归一化后的信号进行检测
    # 此时 penalty=1 左右就很敏感，penalty=10 就会非常清爽
    algo = rpt.Pelt(model="l2").fit(norm_signal)
    cp_points = algo.predict(pen=penalty)

    # 4. 绘图
    plt.figure(figsize=(20, 10))
    x = np.arange(len(recent_df))

    # 绘制实际价格
    plt.plot(x, recent_df['day_a_clearing_price'], color='black', linewidth=1.5, label='实际日前价格', alpha=0.7)

    # 绘制分位数走廊
    plt.fill_between(x, recent_df['lower_band'], recent_df['upper_band'],
                     color='cyan', alpha=0.1, label='动态策略打板区间 (10%-90%)')

    # 绘制日期分割线和变点预警
    last_date = None
    for i, row in recent_df.iterrows():
        # 日期分割线：当日期变化时画一条深色虚线
        current_date = row['date']
        if last_date is not None and current_date != last_date:
            plt.axvline(x=i, color='blue', linestyle='--', linewidth=1, alpha=0.5)
            plt.text(i, plt.ylim()[1] * 0.95, str(current_date).split(' ')[0], color='blue', fontweight='bold')
        last_date = current_date

    # 绘制变点预警 (红色点状线)
    for cp in cp_points[:-1]:
        plt.axvline(x=cp, color='red', linestyle=':', linewidth=1.2, alpha=0.6)

    # 坐标轴美化：每隔半天(48点)显示一个时间标签
    plt.xticks(x[::48], recent_df['time_min'][::48], rotation=45)
    plt.title('河南省电力现货最近7日策略全景图 (分位数边界 + 物理变点)', fontsize=16)
    plt.ylabel('电价 (RMB/MWh)')
    plt.legend(loc='upper left', ncol=2)
    plt.tight_layout()
    plt.show()



# ==========================================
# ==========================================
# 修改后的执行入口
# ==========================================

if __name__ == "__main__":
    penalty = 0.3
    # 1. 加载数据
    file_path = 'henan_test20260212.xlsx'
    df = pd.read_excel(file_path)

    # 确保日期格式正确，并按时间排序（这对连续7天绘图至关重要）
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['date', 'time_min']).reset_index(drop=True)

    # 2. 静态全量分布分析 (保持不变，用于查看长期价格水位)
    mu, sigma, q_low, q_high = get_price_statistics(df, q_low_level=0.2, q_high_level=0.95)
    print(f"全量统计：均值={mu:.2f}, 20%分位={q_low:.2f}, 95%分位={q_high:.2f}")
    plot_price_distribution_analysis(df['day_a_clearing_price'].dropna(), q_low, q_high)

    # 3. 最近7天动态信号全景复盘
    # 定义驱动价格变化的特征列
    feats = ['net_load', 'wind_only', 'solar_only', 't_morning_peak', 't_evening_peak']

    # 检查数据量是否足够（至少需要 7 * 96 = 672 行）
    if len(df) >= 672:
        print("正在生成最近7天的策略复盘图...")
        plot_seven_day_signals(df, feats, penalty)
    else:
        print(f"数据量不足7天（当前仅有{len(df)}行），将展示全部现有数据的图表。")
        plot_seven_day_signals(df, feats, penalty)

    # 4. (可选) 如果你依然想看某个特定日期的精细放大图，可以保留以下逻辑
    # target_dt = '2025-10-01'
    # ... 原有的 day_df 绘图逻辑 ...