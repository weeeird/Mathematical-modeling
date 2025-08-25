import numpy as np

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

# ====================== 4. 模糊综合评价 ======================
def fuzzy_comprehensive_evaluation(ahp_weights, entropy_weights, membership_values):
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

# ====================== 示例数据 ======================
# 1. 二级指标的实际值（2020-2022 年）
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

# 2. 隶属函数参数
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

# 3. 计算每个二级指标的隶属度
membership_values = {}
for indicator, values in secondary_indicator_values.items():
    membership_values[indicator] = []
    for value in values:
        params = membership_params[indicator]
        mu = semi_trapezoid_membership(value, **params)
        membership_values[indicator].append(mu)

print("隶属度值:", membership_values)

# 4. AHP 权重计算（一级指标权重）
criteria_matrix = np.array(
    [[1.   ,     0.96160932, 1.12867013],
    [1.03992336 ,1.       ,  1.17373044],
    [0.88599846,0.85198438,1.        ]]
)
ahp_weights = ahp_weight(criteria_matrix)
print("AHP 权重（一级指标）:", ahp_weights)

def min_max_normalize(data_matrix):
    """
    Min-Max 标准化
    :param data_matrix: 原始数据矩阵（每行是一个指标，每列是一个样本）
    :return: 标准化后的数据矩阵
    """
    min_vals = np.min(data_matrix, axis=1, keepdims=True)
    max_vals = np.max(data_matrix, axis=1, keepdims=True)
    normalized_matrix = (data_matrix - min_vals) / (max_vals - min_vals + 1e-10)
    return normalized_matrix

data_matrix = np.array(list(secondary_indicator_values.values()))
# 在熵权法权重计算之前，对数据进行标准化
normalized_data_matrix = min_max_normalize(data_matrix)
entropy_weights = entropy_weight(normalized_data_matrix)
# 5. 熵权法权重计算（二级指标权重）
# 将数据转换为矩阵形式（每行是一个指标，每列是一个样本）
print("熵权法权重（二级指标）:", entropy_weights)

# 6. 模糊综合评价
# 计算每年的综合隶属度
years = [2020, 2021, 2022]
for i, year in enumerate(years):
    # 获取当年的隶属度值
    year_membership_values = [membership_values[indicator][i] for indicator in secondary_indicator_values.keys()]
    # 计算综合隶属度
    comprehensive_membership = fuzzy_comprehensive_evaluation(ahp_weights, entropy_weights, year_membership_values)
    print(f"{year} 年综合隶属度:", comprehensive_membership)