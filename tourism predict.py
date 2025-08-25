import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from matplotlib import font_manager

# 设置支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# ====================== 1. 隶属函数计算 ======================
def semi_trapezoid_membership(x, a, b, type='left'):
    """
    半梯形隶属函数
    :param x: 指标值
    :param a: 参数 a
    :param b: 参数 b
    :param type: 类型，'left' 或 'right'
    :return: 隶属度
    """
    if type == 'left':
        if x <= a:
            return 1
        elif a < x < b:
            return (b - x) / (b - a)
        else:
            return 0
    elif type == 'right':
        if x <= a:
            return 0
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return 1
    else:
        raise ValueError("类型必须是 'left' 或 'right'")

# ====================== 2. 层次分析法（AHP）计算权重 ======================
def ahp_weight(criteria_matrix):
    """
    层次分析法计算权重
    :param criteria_matrix: 判断矩阵
    :return: 权重向量
    """
    # 计算每一列的和
    col_sum = np.sum(criteria_matrix, axis=0)
    # 归一化矩阵
    normalized_matrix = criteria_matrix / col_sum
    # 计算权重向量
    weights = np.mean(normalized_matrix, axis=1)
    return weights

# ====================== 3. 熵权法计算权重 ======================
def entropy_weight(data_matrix):
    """
    熵权法计算权重
    :param data_matrix: 原始数据矩阵（每行是一个样本，每列是一个指标）
    :return: 权重向量
    """
    # 数据标准化
    normalized_matrix = data_matrix / np.sum(data_matrix, axis=0, keepdims=True)
    # 计算熵值
    k = 1 / np.log(data_matrix.shape[0])
    entropy = -k * np.sum(normalized_matrix * np.log(normalized_matrix + 1e-10), axis=0)
    # 计算差异系数
    diff_coefficient = 1 - entropy
    # 计算权重
    weights = diff_coefficient / np.sum(diff_coefficient)
    return weights

# ====================== 4. 模糊综合评价 ======================
def fuzzy_comprehensive_evaluation(ahp_weights, entropy_weights, membership_values):
    """
    模糊综合评价
    :param ahp_weights: AHP 权重（一级指标权重）
    :param entropy_weights: 熵权法权重（二级指标权重）
    :param membership_values: 隶属度值（二级指标隶属度）
    :return: 综合隶属度
    """
    # 检查形状是否匹配
    if len(membership_values) != len(entropy_weights):
        raise ValueError(f"membership_values 和 entropy_weights 的长度不匹配: "
                         f"{len(membership_values)} != {len(entropy_weights)}")

    # 将二级指标权重分配到一级指标
    primary_entropy_weights = [
        np.sum(entropy_weights[:2]),  # N
        np.sum(entropy_weights[2:5]),  # E
        np.sum(entropy_weights[5:])   # S
    ]
    primary_entropy_weights /= np.sum(primary_entropy_weights)  # 归一化

    # 计算每个一级指标的综合隶属度
    primary_membership_values = [
        np.sum(membership_values[:2] * entropy_weights[:2]) / np.sum(entropy_weights[:2]),  # N
        np.sum(membership_values[2:5] * entropy_weights[2:5]) / np.sum(entropy_weights[2:5]),  # E
        np.sum(membership_values[5:] * entropy_weights[5:]) / np.sum(entropy_weights[5:])   # S
    ]

    # 计算综合隶属度
    comprehensive_membership = np.sum(ahp_weights * primary_membership_values)
    return comprehensive_membership

# ====================== 5. 时间序列模型训练与预测 ======================
def predict_with_arima(series, order=(1, 0, 0), steps=20):
    """
    使用 ARIMA 模型进行时间序列预测
    :param series: 时间序列数据
    :param order: ARIMA 模型的 (p, d, q) 参数
    :param steps: 预测步数
    :return: 预测值
    """
    model = ARIMA(series, order=order)
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)  # 预测未来 20 年
    return forecast

# ====================== 6. 数据准备与预测 ======================
# 2020-2022 年的指标数据
data = {
    '人均冰川面积': [23.53, 23.362937, 23.19706015],
    '碳排放/碳足迹': [360456420, 367206420, 373704083],
    '旅游收入': [108383883, 119520965, 134631332],
    '人均收入': [48708, 50461, 51146],
    '城市经济收益': [10, 8, 6],  # %
    '游客数量': [1675000, 1783900, 1925000],
    '人均道路长度': [0.0060212328, 0.0059432575, 0.0058903770],
    '季节性游客集中率': [0.45, 0.5, 0.46]
}

# 转换为 DataFrame，并设置时间序列索引
df = pd.DataFrame(data, index=pd.to_datetime([2020, 2021, 2022], format='%Y'))

# 预测未来 20 年各指标
future_years = pd.date_range(start='2023', periods=21, freq='Y')  # 2023-2043 年
future_df = pd.DataFrame(index=future_years)

for column in df.columns:
    future_df[column] = predict_with_arima(df[column], steps=len(future_years))

# 合并实际值和预测值
combined_df = pd.concat([df, future_df])

# ====================== 7. 计算隶属度 ======================
# 隶属函数参数
membership_params = {
    '人均冰川面积': {'a': 20, 'b': 25, 'type': 'right'},
    '碳排放/碳足迹': {'a': 300000000, 'b': 400000000, 'type': 'left'},
    '旅游收入': {'a': 100000000, 'b': 150000000, 'type': 'right'},
    '人均收入': {'a': 40000, 'b': 60000, 'type': 'right'},
    '城市经济收益': {'a': 5, 'b': 20, 'type': 'right'},
    '游客数量': {'a': 1500000, 'b': 2000000, 'type': 'right'},
    '人均道路长度': {'a': 0.005, 'b': 0.01, 'type': 'right'},
    '季节性游客集中率': {'a': 0.3, 'b': 0.6, 'type': 'left'}
}

# 计算每年的隶属度
membership_values = {}
for indicator, values in combined_df.items():
    membership_values[indicator] = []
    for value in values:
        params = membership_params[indicator]
        mu = semi_trapezoid_membership(value, **params)
        membership_values[indicator].append(mu)

# 转换为 DataFrame
membership_df = pd.DataFrame(membership_values, index=combined_df.index)

# ====================== 8. 计算综合隶属度 ======================
# AHP 权重计算（一级指标权重）
criteria_matrix = np.array([
    [1, 0.62790698, 0.9],
    [1.59259259, 1, 1.43333333],
    [1.11111111, 0.69767442, 1]
])
ahp_weights = ahp_weight(criteria_matrix)
print("AHP 权重（一级指标）:", ahp_weights)

# 熵权法权重计算（二级指标权重）
data_matrix = combined_df.values  # 使用 combined_df 的数据，形状为 (24, 8)
entropy_weights = entropy_weight(data_matrix)  # 直接传入，无需转置
print("熵权法权重（二级指标）:", entropy_weights)

# 检查 entropy_weights 的长度
if len(entropy_weights) != len(membership_params):
    raise ValueError(f"entropy_weights 的长度不正确: 应为 {len(membership_params)}，实际为 {len(entropy_weights)}")

# 计算每年的综合隶属度
def calculate_comprehensive_membership(row, entropy_weights):
    """
    计算某一年的综合隶属度
    :param row: 某一年的指标值
    :param entropy_weights: 二级指标权重
    :return: 综合隶属度
    """
    membership_values = []
    for indicator, value in row.items():
        params = membership_params[indicator]
        mu = semi_trapezoid_membership(value, **params)
        membership_values.append(mu)
    return fuzzy_comprehensive_evaluation(ahp_weights, entropy_weights, membership_values)

# 应用计算综合隶属度
combined_df['综合隶属度'] = combined_df.apply(
    lambda row: calculate_comprehensive_membership(row, entropy_weights),
    axis=1
)

# ====================== 9. 绘制预测图 ======================
plt.figure(figsize=(12, 6))
plt.plot(combined_df.index[:3], combined_df['综合隶属度'][:3], marker='o', label='实际值')
plt.plot(combined_df.index[2:], combined_df['综合隶属度'][2:], marker='o', linestyle='--', label='预测值')
plt.title('综合隶属度预测 (2020-2043)')
plt.xlabel('年份')
plt.ylabel('综合隶属度')
plt.legend()
plt.grid(True)
plt.show()

# 输出预测结果
print("未来 20 年综合隶属度预测结果:")
print(combined_df[['综合隶属度']].loc['2023':])