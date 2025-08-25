import numpy as np

def consistency_check(judgment_matrix):
    """
    一致性检验
    :param judgment_matrix: 判断矩阵
    :return: 权重向量, 最大特征值, 一致性指标, 随机一致性比率
    """
    # 1. 计算权重向量
    col_sum = np.sum(judgment_matrix, axis=0)  # 计算每一列的和
    normalized_matrix = judgment_matrix / col_sum  # 归一化矩阵
    weights = np.mean(normalized_matrix, axis=1)  # 计算权重向量

    # 2. 计算最大特征值 λ_max
    weighted_vector = np.dot(judgment_matrix, weights)  # 计算加权向量
    lambda_max = np.sum(weighted_vector / weights) / len(weights)  # 计算最大特征值

    # 3. 计算一致性指标 CI
    n = len(judgment_matrix)  # 矩阵阶数
    CI = (lambda_max - n) / (n - 1)  # 一致性指标

    # 4. 计算随机一致性比率 CR
    RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}  # 随机一致性指标
    CR = CI / RI[n]  # 随机一致性比率

    return weights, lambda_max, CI, CR

# ====================== 示例 ======================
# 判断矩阵
judgment_matrix = np.array([
    [1, 0.62790698, 0.9],
    [1.59259259, 1, 1.43333333],
    [1.11111111, 0.69767442, 1]
])

# 一致性检验
weights, lambda_max, CI, CR = consistency_check(judgment_matrix)

print("权重向量:", weights)
print("最大特征值 (λ_max):", lambda_max)
print("一致性指标 (CI):", CI)
print("随机一致性比率 (CR):", CR)

# 判断一致性是否通过
if CR < 0.1:
    print("一致性检验通过 (CR < 0.1)")
else:
    print("一致性检验未通过 (CR >= 0.1)，需要重新调整判断矩阵")