import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from chinese_calendar import is_holiday
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import lightgbm as lgb
from catboost import CatBoostRegressor
import matplotlib.pyplot as plt
# ==========================================
# 1. 数据清洗与初步特征工程
# ==========================================
def load_and_clean_data(file_path):
    df = pd.read_excel(file_path)
    # 1.1 重新copy数据，处理wind缺失
    df_clean = df.copy()
    print("数据的所有列名：", df.columns.tolist())
    # 标记wind是否有效（针对9月缺失），填充为0
    df_clean['wind_valid'] = df_clean['wind'].notna().astype(int)
    df_clean['wind'] = df_clean['wind'].fillna(0)
    
    # 1.2 建立week_mark (1-7) 和 is_holiday
    df_clean['date'] = pd.to_datetime(df_clean['date'])
    df_clean['week_mark'] = df_clean['date'].dt.weekday + 1
    df_clean['is_holiday'] = df_clean['date'].apply(lambda x: 1 if is_holiday(x) else 0)
    
    # 建立时间点位 (1-96)
    df_clean['point_idx'] = (df_clean.index % 96) + 1
    
    return df_clean

# ==========================================
# 2. 特征构建与筛选
# ==========================================
def build_features(df):
    target_col = 'day_a_clearing_price'
    
    # 1. 滞后特征构建
    for col in [target_col, 'load', 'wind', 'solar']:
        if col in df.columns:
            df[f'{col}_lag_96'] = df[col].shift(96)
    
    # # 2. 净负荷计算
    # if 'load' in df.columns and 'wind' in df.columns:
    #     df['net_load'] = df['load'] - df['wind'] - df.get('solar', 0)
    
    # 3. 确定数值特征列（排除非数值和目标列）
    features_only_df = df.select_dtypes(include=[np.number]).drop(columns=[target_col], errors='ignore')
    # 进一步排除全空或全零的无效列
    valid_feature_cols = features_only_df.columns[features_only_df.std() > 0].tolist()
    
    # --- 核心修正：仅为计算重要性/相关性创建“干净”的子集 ---
    # 这一步是为了过滤掉 2月5日 这种没有价格的行，防止模型报错
    clean_mask = df[target_col].notna()
    X_clean = features_only_df.loc[clean_mask, valid_feature_cols].fillna(0) # 特征缺失补0
    y_clean = df.loc[clean_mask, target_col]
    
    # 4. 计算相关性
    corr = X_clean.corrwith(y_clean).abs().sort_values(ascending=False)
    
    # 5. 计算特征重要性（现在 y_clean 绝对没有 NaN 了）
    rf_temp = RandomForestRegressor(n_estimators=50, random_state=42)
    rf_temp.fit(X_clean, y_clean)
    importance = pd.Series(rf_temp.feature_importances_, index=valid_feature_cols).sort_values(ascending=False)
    
    # 返回原始 df (包含2月5日的空行), 特征列名, 以及分析结果
    return df, valid_feature_cols, corr, importance

# ==========================================
# 3. 核心：滑动窗口滚动推断与评估
# ==========================================
def walk_forward_validation(df, feature_cols):
    target_col = 'day_a_clearing_price'

    # 设定测试范围：最后7天 (7 * 96个点)
    test_steps = 7 * 96
    results_list = []
    
    # 定义5个模型
    models = {
        'LightGBM': lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, verbose=-1),
        'CatBoost': CatBoostRegressor(iterations=500, learning_rate=0.05, verbose=0)
    }

    # 模拟滚动推断（按天滚动，提高计算效率）
    for day in range(7):
        start_idx = len(df) - test_steps + (day * 96)
        end_idx = start_idx + 96
        
        train_data = df.iloc[:start_idx]
        test_data = df.iloc[start_idx:end_idx]
        
       # 训练集：必须删掉没价格的行，否则模型无法学习
        train_clean = train_data.dropna(subset=[target_col])
        X_train, y_train = train_clean[feature_cols], train_clean[target_col]
        
        # 测试集：保留所有行（即使 y 是 NaN），特征缺失用 0 填充
        X_test = test_data[feature_cols].fillna(0)
        y_test = test_data[target_col] 
        
        # 归一化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 存储结果：Actual 将会包含 2月5日的 NaN
        day_preds = pd.DataFrame({
            'Actual': y_test.values,
            'Time_Tag': test_data['time_min'].values # 增加时间标签校验
        })

        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            day_preds[name] = model.predict(X_test_scaled)
        
        results_list.append(pd.DataFrame(day_preds))
        print(f"Day {day+1}/7 滚动推断完成...")

    all_results = pd.concat(results_list).reset_index(drop=True)
    return all_results

# ==========================================
# 4. 分段指标统计函数
# ==========================================
def calculate_metrics(df_res):
    def get_stats(y_true, y_pred):
        # --- 核心修正：过滤掉 NaN 行后再计算指标 ---
        # 针对 2月5日 这种没有实际价格的情况
        mask = ~np.isnan(y_true)
        if not np.any(mask): # 如果全天都没数据，返回空值
            return np.nan, np.nan, np.nan
            
        y_t = y_true[mask]
        y_p = y_pred[mask]
        
        # 防止分母为0
        y_true_safe = np.where(y_t == 0, 1e-6, y_t)
        
        rmse = np.sqrt(mean_squared_error(y_t, y_p))
        mae = mean_absolute_error(y_t, y_p)
        mape = np.mean(np.abs((y_t - y_p) / y_true_safe))
        return rmse, mape, mae

    model_names = [c for c in df_res.columns if c not in ['Actual', 'Time_Tag']]
    metrics_table = []
    
    # 预先生成每个点对应的点位索引 (0-95)
    point_indices = np.arange(len(df_res)) % 96

    for name in model_names:
        # 1. 全天指标 (跳过NaN)
        all_rmse, all_mape, all_mae = get_stats(df_res['Actual'], df_res[name])
        
        # 2. 午间光伏段 (点位 40-56)
        noon_mask = (point_indices >= 40) & (point_indices <= 56)
        noon_df = df_res.iloc[noon_mask]
        _, _, noon_mae = get_stats(noon_df['Actual'], noon_df[name])
        
        # 3. 晚高峰段 (点位 72-84)
        peak_mask = (point_indices >= 72) & (point_indices <= 84)
        peak_df = df_res.iloc[peak_mask]
        _, _, peak_mae = get_stats(peak_df['Actual'], peak_df[name])
        
        metrics_table.append({
            'Model': name,
            'All_Day_RMSE': round(all_rmse, 2) if not np.isnan(all_rmse) else "N/A",
            'All_Day_MAE': round(all_mae, 2) if not np.isnan(all_mae) else "N/A",
            'Noon_Solar_MAE': round(noon_mae, 2) if not np.isnan(noon_mae) else "N/A",
            'Evening_Peak_MAE': round(peak_mae, 2) if not np.isnan(peak_mae) else "N/A",
            'MAPE': f"{round(all_mape * 100, 2)}%" if not np.isnan(all_mape) else "N/A"
        })
        
    return pd.DataFrame(metrics_table)



def plot_prediction_comparison(df_res, df_main):
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass

    # 1. 提取最后 96 个点的数据 (最后一天)
    last_96_info = df_main.tail(96).copy()
    last_96_res = df_res.tail(96).copy()
    
    # 2. 动态获取日期和周几
    target_date_dt = last_96_info['date'].iloc[0]
    predict_date_str = target_date_dt.strftime('%Y-%m-%d')
    # 定义星期映射
    week_list = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    day_of_week = week_list[target_date_dt.weekday()]
    
    # 获取时间标签
    time_labels = last_96_info['time_min'].astype(str).tolist()
    x_indices = np.arange(len(time_labels)) # 用于阶梯图的数值索引

    plt.figure(figsize=(16, 8))
    
    # 3. 绘制阶梯图 (where='post' 表示价格在当前时刻后保持不变)
    # 实际值：黑色粗虚阶梯
    plt.step(x_indices, last_96_info['day_a_clearing_price'].values, 
             where='post', label='实际节点电价 (Actual)', 
             color='black', linewidth=2.5, linestyle='--', zorder=3)
    
    # 预测值：CatBoost 红色阶梯
    if 'CatBoost' in last_96_res.columns:
        plt.step(x_indices, last_96_res['CatBoost'].values, 
                 where='post', label='CatBoost 预测曲线', 
                 color='#d62728', alpha=0.9, linewidth=2)
    
    # 预测值：LightGBM 蓝色阶梯
    if 'LightGBM' in last_96_res.columns:
        plt.step(x_indices, last_96_res['LightGBM'].values, 
                 where='post', label='LightGBM 预测曲线', 
                 color='#1f77b4', alpha=0.7, linewidth=1.5)

    # 4. 标注特殊时段
    plt.axvspan(40, 56, color='yellow', alpha=0.1, label='午间光伏段 (10:00-14:00)')
    plt.axvspan(72, 84, color='orange', alpha=0.1, label='晚高峰段 (18:00-21:00)')

    # 5. 图表美化与标注
    plt.title(f'河南省日前节点电价预测对比\n日期: {predict_date_str} ({day_of_week})', fontsize=16, fontweight='bold')
    plt.xlabel('时间 (15min 断面)', fontsize=12)
    plt.ylabel('电价 (RMB/MWh)', fontsize=12)
    
    # 设置横轴刻度显示
    plt.xticks(x_indices[::4], time_labels[::4], rotation=45)
    
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.axhline(0, color='black', linewidth=0.8, linestyle='-', alpha=0.3) # 零电价基准线
    plt.legend(loc='upper right', frameon=True, shadow=True)
    
    plt.tight_layout()
    plt.show()

# 调用方式（注意传入两个参数）：
def plot_full_analysis_comparison(df_res, df_main):
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass

    # 1. 提取最后 96 个点
    last_96_info = df_main.tail(96).copy()
    last_96_res = df_res.tail(96).copy()
    
    # 动态获取日期和星期
    target_date_dt = last_96_info['date'].iloc[0]
    predict_date_str = target_date_dt.strftime('%Y-%m-%d')
    week_list = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    day_of_week = week_list[target_date_dt.weekday()]
    
    time_labels = last_96_info['time_min'].astype(str).tolist()
    x_indices = np.arange(len(time_labels))

    fig, ax1 = plt.subplots(figsize=(18, 9))
    
    # --- 左轴：电价 (阶梯图) ---
    ax1.set_ylabel('电价 (RMB/MWh)', fontsize=12, fontweight='bold')
    lns1 = ax1.step(x_indices, last_96_info['day_a_clearing_price'].values, where='post', 
                    label='实际电价', color='black', linewidth=3, linestyle='--', zorder=5)
    lns2 = ax1.step(x_indices, last_96_res['CatBoost'].values, where='post', 
                    label='CatBoost 预测', color='#d62728', linewidth=2, zorder=4)
    ax1.axhline(0, color='gray', linewidth=0.8, alpha=0.5)

    # --- 右轴：功率 (折线图) ---
    ax2 = ax1.twinx()
    ax2.set_ylabel('功率 (MW)', fontsize=12, color='blue', fontweight='bold')
    
    # 根据你提供的列名进行匹配：
    # 负荷
    lns3 = ax2.plot(x_indices, last_96_info['load'], label='总负荷', color='blue', alpha=0.4, linewidth=1.5)
    
    # 净负荷 (如果没有预设列，则动态计算)
    if 'net_load' in last_96_info.columns:
        lns4 = ax2.plot(x_indices, last_96_info['net_load'], label='净负荷', color='purple', alpha=0.8, linewidth=2)
    
    # 光伏 (尝试匹配 solar_only 或 solar)
    s_col = 'solar_only' if 'solar_only' in last_96_info.columns else 'solar'
    if s_col in last_96_info.columns:
        lns5 = ax2.plot(x_indices, last_96_info[s_col], label='光伏出力', color='orange', alpha=0.7, linestyle='-')
    else:
        lns5 = []

    # 风电 (尝试匹配 wind_only 或 wind)
    w_col = 'wind_only' if 'wind_only' in last_96_info.columns else 'wind'
    if w_col in last_96_info.columns:
        lns6 = ax2.plot(x_indices, last_96_info[w_col], label='风电出力', color='green', alpha=0.7, linestyle='-')
    else:
        lns6 = []
    
    # --- 合并图例 ---
    # 过滤掉空的列表
    all_lns = lns1 + lns2 + lns3 
    if isinstance(lns4, list): all_lns += lns4
    if isinstance(lns5, list): all_lns += lns5
    if isinstance(lns6, list): all_lns += lns6
    
    labs = [l.get_label() for l in all_lns]
    ax1.legend(all_lns, labs, loc='upper left', ncol=2, frameon=True)

    # 细节美化
    plt.title(f'河南电价与量化指标综合复盘图\n日期: {predict_date_str} ({day_of_week})', fontsize=16, fontweight='bold')
    ax1.set_xticks(x_indices[::4])
    ax1.set_xticklabels(time_labels[::4], rotation=45)
    ax1.grid(True, linestyle=':', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

 
def plot_long_term_analysis(df_res, df_main):
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass

    # 1. 自动对齐预测结果和原始数据
    # 预测结果通常是最后 7 天 (672个点)，我们需要取出对应时段的物理量
    plot_len = len(df_res)
    res_data = df_res.copy()
    info_data = df_main.tail(plot_len).copy().reset_index(drop=True)
    
    # 2. 构造连续的时间轴标签
    # 将日期和时间合并，例如 "02-01 12:00"
    time_axis = []
    for i in range(len(info_data)):
        row = info_data.iloc[i]
        # 只在每天的 00:00 标注日期，其余只标注时间，防止横轴太乱
        if row['time_min'] == "00:15":
            time_axis.append(row['date'].strftime('%m-%d') + "\n" + str(row['time_min']))
        else:
            time_axis.append(str(row['time_min']))
    
    x_indices = np.arange(plot_len)

    # 3. 创建超长画布
    fig, ax1 = plt.subplots(figsize=(max(20, plot_len // 20), 10)) # 根据点数动态调整长度
    
    # --- 左轴：电价 (阶梯图) ---
    ax1.set_ylabel('电价 (RMB/MWh)', fontsize=14, fontweight='bold')
    lns1 = ax1.step(x_indices, info_data['day_a_clearing_price'].values, where='post', 
                    label='实际电价', color='red', linewidth=2, linestyle='--', alpha=0.6, zorder=5)
    
    if 'CatBoost' in res_data.columns:
        lns2 = ax1.step(x_indices, res_data['CatBoost'].values, where='post', 
                        label='CatBoost 预测', color='blue', linewidth=1, zorder=4)
    if 'LightGBM' in res_data.columns:
        lns3 = ax1.step(x_indices, res_data['LightGBM'].values, where='post',
                        label='LightGBM 预测', color='green', linewidth=1, zorder=4)

    ax1.axhline(0, color='blue', linewidth=1, alpha=0.2)

    # --- 右轴：功率 (折线图) ---
    ax2 = ax1.twinx()
    ax2.set_ylabel('功率 (MW)', fontsize=14, color='blue', fontweight='bold')
    
    # 绘制净负荷
    if 'net_load' in info_data.columns:
        lns4 = ax2.plot(x_indices, info_data['net_load'], label='净负荷', color='purple', alpha=0.4, linewidth=1.5)
    
    # 绘制新能源 (自动适配列名)
    s_col = 'solar_only' if 'solar_only' in info_data.columns else 'solar'
    w_col = 'wind_only' if 'wind_only' in info_data.columns else 'wind'
    
    if s_col in info_data.columns:
        lns5 = ax2.plot(x_indices, info_data[s_col], label='光伏出力', color='orange', alpha=0.3, linestyle='-')
    if w_col in info_data.columns:
        lns6 = ax2.plot(x_indices, info_data[w_col], label='风电出力', color='green', alpha=0.3, linestyle='-')

    # 4. 图例与美化
    # 合并图例
    all_lns = lns1 + lns2 + lns3 + lns4 + lns5 + lns6
    labs = [l.get_label() for l in all_lns]
    ax1.legend(all_lns, labs, loc='upper left', ncol=5, frameon=True, fontsize=12)

    # 设置横轴刻度：每 6 小时标注一次
    ax1.set_xticks(x_indices[::24])
    ax1.set_xticklabels([time_axis[i] for i in range(0, plot_len, 24)], rotation=0, fontsize=10)
    
    # 增加天与天之间的分割线
    for i in range(0, plot_len, 96):
        ax1.axvline(i, color='gray', linewidth=1, alpha=0.4, linestyle='-')

    plt.title(f'河南省电力现货市场长周期复盘全景图 ({plot_len//96}天滚动推断)', fontsize=18, fontweight='bold')
    ax1.grid(True, axis='y', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    # 建议保存为高分辨率图片，方便缩放查看细节
    plt.savefig('电价预测长周期复盘.png', dpi=300)
    plt.show()



# ==========================================
# 主程序运行
# ==========================================
# 1. 加载与清洗
df_main = load_and_clean_data('henan_test20260212.xlsx')

# 2. 特征工程
df_feat, feat_cols, corr_rank, imp_rank = build_features(df_main)
print("\n相关性排名前5:\n", corr_rank.head(5))
print("\n重要性排名前5:\n", imp_rank.head(5))

# 3. 滚动验证
final_preds = walk_forward_validation(df_feat, feat_cols)

# 4. 输出评估
report = calculate_metrics(final_preds)
print("\n--- 不同模型分段与全天预测精度对比 ---")
print(report.to_string(index=False))

# 5. 导出结果
final_preds.to_excel('河南电价多模型滚动预测对比.xlsx', index=False)


#6. 生成图片
print(df_main[df_main['date'] == '2026-02-05']['day_a_clearing_price'])
# plot_prediction_comparison(final_preds, df_main)
# plot_full_analysis_comparison(final_preds, df_main)
plot_long_term_analysis(final_preds, df_main)
