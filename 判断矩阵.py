import numpy as np

# ====================== 1. 熵权法计算权重 ======================
def entropy_weight(data_matrix):
    """
    熵权法计算权重
    :param data_matrix: 原始数据矩阵（每行是一个指标，每列是一个样本）
    :return: 权重向量
    """
    # 数据标准化
    normalized_matrix = data_matrix / np.sum(data_matrix, axis=1, keepdims=True)
    # 计算熵值
    k = 1 / np.log(data_matrix.shape[1])
    entropy = -k * np.sum(normalized_matrix * np.log(normalized_matrix + 1e-10), axis=1)
    # 计算差异系数
    diff_coefficient = 1 - entropy
    # 计算权重
    weights = diff_coefficient / np.sum(diff_coefficient)
    return weights

# ====================== 2. 构建一级指标判断矩阵 ======================
def build_judgment_matrix(weights):
    """
    构建判断矩阵
    :param weights: 权重向量
    :return: 判断矩阵
    """
    n = len(weights)
    judgment_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            judgment_matrix[i, j] = weights[i] / weights[j]
    return judgment_matrix

# ====================== 示例数据 ======================
# 二级指标的实际值（2020-2022 年）
data_matrix = np.array([
    [23.53, 23.362937, 23.19706015],  # 人均冰川面积（N）
    [360456420, 367206420, 373704083],  # 碳排放/碳足迹（N）
    [108383883, 119520965, 134631332],  # 旅游收入（E）
    [48708, 50461, 51146],  # 人均收入（E）
    [10, 8, 6],  # 城市经济收益（E）
    [1675000, 1783900, 1925000],  # 游客数量（S）
    [0.0060212328, 0.0059432575, 0.0058903770],  # 人均道路长度（S）
    [0.45, 0.5, 0.46]  # 季节性游客集中率（S）
])
secondary_indicator_values = {
    '人均冰川面积': [23.53, 23.362937, 23.19706015],
    '碳排放/碳足迹': [360456420, 367206420, 373704083],
    '旅游收入': [108383883, 119520965, 134631332],
    '人均收入': [48708, 50461, 51146],
    '城市经济收益': [10, 8, 6],  # %
    '游客数量': [1675000, 1783900, 1925000],
    '人均道路长度': [0.0060212328, 0.0059432575, 0.0058903770],
    '季节性游客集中率': [0.45, 0.5, 0.46]
}
# def min_max_normalize(data_matrix):
#     """
#     Min-Max 标准化
#     :param data_matrix: 原始数据矩阵（每行是一个指标，每列是一个样本）
#     :return: 标准化后的数据矩阵
#     """
#     min_vals = np.min(data_matrix, axis=1, keepdims=True)
#     max_vals = np.max(data_matrix, axis=1, keepdims=True)
#     normalized_matrix = (data_matrix - min_vals) / (max_vals - min_vals + 1e-10)
#     return normalized_matrix

# data_matrix = np.array(list(secondary_indicator_values.values()))
# # 在熵权法权重计算之前，对数据进行标准化
# normalized_data_matrix = min_max_normalize(data_matrix)
# weights_secondary = entropy_weight(normalized_data_matrix)

# print("二级指标权重:", weights_secondary)

# 2. 计算一级指标权重
# 假设一级指标与二级指标的对应关系如下：
# - 自然环境（N）：人均冰川面积、碳排放/碳足迹
# - 经济环境（E）：旅游收入、人均收入、城市经济收益
# - 社会环境（S）：游客数量、人均道路长度、季节性游客集中率
weights_primary = np.array(
    [1.503850241,1.563889,1.332409]# S
)
weights_primary /= np.sum(weights_primary)  # 归一化

# 3. 构建一级指标判断矩阵
judgment_matrix_primary = build_judgment_matrix(weights_primary)
print("一级指标判断矩阵:\n", judgment_matrix_primary)