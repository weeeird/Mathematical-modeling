import numpy as np
import matplotlib.pyplot as plt

# ====================== 1. Define Membership Functions ======================
def semi_trapezoid_membership(x, a, b, type='left'):
    """
    Semi-trapezoidal membership function
    :param x: Indicator value
    :param a: Parameter a
    :param b: Parameter b
    :param type: Type, 'left' or 'right'
    :return: Membership degree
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
        raise ValueError("Type must be 'left' or 'right'")

def triangle_membership(x, a, b, c):
    """
    Triangular membership function
    :param x: Indicator value
    :param a: Left boundary
    :param b: Vertex
    :param c: Right boundary
    :return: Membership degree
    """
    if x <= a or x >= c:
        return 0
    elif a < x <= b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

# ====================== 2. Define Evaluation Levels ======================
def evaluate_level(x, params):
    """
    Calculate membership degrees for three levels (High, Medium, Low)
    :param x: Indicator value
    :param params: Membership function parameters
    :return: Membership degrees (High, Medium, Low)
    """
    mu_high = semi_trapezoid_membership(x, params['high']['a'], params['high']['b'], type='right')
    mu_mid = triangle_membership(x, params['mid']['a'], params['mid']['b'], params['mid']['c'])
    mu_low = semi_trapezoid_membership(x, params['low']['a'], params['low']['b'], type='left')
    return mu_high, mu_mid, mu_low

# ====================== 3. Define 2022 Original Data ======================
# 2022原始数据
original_data_2022 = {
    'Glacier Area': 23.19706015,
    'Carbon Footprint': 373704083,
    'Tourism Revenue': 134631332,
    'Per Capita Income': 51146,
    'Urban Economic Benefit': 17,  # %
    'Number of Tourists': 1925000,
    'Per Capita Road Length': 0.0058903770,
    'Seasonal Tourist Concentration Rate': 0.46
}

# 权重
entropy_weights = np.array([
    0.171521329, 0.170251301, 0.128732871, 0.110153785,
    0.116530328, 0.090001197, 0.09251876, 0.120290073
])

# 隶属函数参数
membership_params = {
    'Glacier Area': {
        'high': {'a': 22, 'b': 25},  # High
        'mid': {'a': 20, 'b': 22, 'c': 24},  # Medium
        'low': {'a': 20, 'b': 22}  # Low
    },
    'Carbon Footprint': {
        'high': {'a': 350000000, 'b': 400000000},  # High
        'mid': {'a': 300000000, 'b': 350000000, 'c': 400000000},  # Medium
        'low': {'a': 300000000, 'b': 350000000}  # Low
    },
    'Tourism Revenue': {
        'high': {'a': 120000000, 'b': 150000000},  # High
        'mid': {'a': 90000000, 'b': 120000000, 'c': 150000000},  # Medium
        'low': {'a': 90000000, 'b': 120000000}  # Low
    },
    'Per Capita Income': {
        'high': {'a': 50000, 'b': 60000},  # High
        'mid': {'a': 40000, 'b': 50000, 'c': 60000},  # Medium
        'low': {'a': 40000, 'b': 50000}  # Low
    },
    'Urban Economic Benefit': {
        'high': {'a': 8, 'b': 20},  # High
        'mid': {'a': 5, 'b': 8, 'c': 20},  # Medium
        'low': {'a': 5, 'b': 8}  # Low
    },
    'Number of Tourists': {
        'high': {'a': 1800000, 'b': 2000000},  # High
        'mid': {'a': 1500000, 'b': 1800000, 'c': 2000000},  # Medium
        'low': {'a': 1500000, 'b': 1800000}  # Low
    },
    'Per Capita Road Length': {
        'high': {'a': 0.007, 'b': 0.01},  # High
        'mid': {'a': 0.005, 'b': 0.007, 'c': 0.01},  # Medium
        'low': {'a': 0.005, 'b': 0.007}  # Low
    },
    'Seasonal Tourist Concentration Rate': {
        'high': {'a': 0.5, 'b': 0.6},  # High
        'mid': {'a': 0.3, 'b': 0.5, 'c': 0.6},  # Medium
        'low': {'a': 0.3, 'b': 0.5}  # Low
    }
}

# ====================== 4. Define Strategies ======================
strategies = {
    'Infrastructure expansion': {
        'Number of Tourists': 1.10,  # +10%
        'Urban Economic Benefit': 0.6  # -2%
    },
    'Promote new energy': {
        'Carbon Footprint': 0.80  # -20%
    },
    'Limit the number of cruise ships': {
        'Number of Tourists': 0.90,  # -10%
        'Tourism Revenue': 0.80  # -20%
    },
    'Build roads': {
        'Per Capita Road Length': 1.20,  # +20%
        'Per Capita Income': 1.05  # +5%
    },
    'Hotel tax increase': {
        'Number of Tourists': 0.90,  # -10%
        'Tourism Revenue': 0.90  # -10%
    }
}

# ====================== 5. Define Strategy Combinations ======================
# 定义策略组合
strategy_combinations = {
    'Combination 1': ['Infrastructure expansion', 'Promote new energy'],
    'Combination 2': ['Limit the number of cruise ships', 'Build roads'],
    'Combination 3': ['Hotel tax increase', 'Promote new energy', 'Build roads'],
    'Combination 4': ['Infrastructure expansion', 'Promote new energy', 'Build roads'],
    'Combination 5': ['Limit the number of cruise ships', 'Hotel tax increase', 'Promote new energy']
}

# ====================== 6. Calculate Total Scores ======================
def calculate_total_score(data):
    """
    Calculate the total score based on the given data
    :param data: Dictionary of indicator values
    :return: Total score
    """
    total_score = 0
    for i, (indicator, value) in enumerate(data.items()):
        params = membership_params[indicator]
        mu_high, mu_mid, mu_low = evaluate_level(value, params)
        weight = entropy_weights[i]
        total_score += (mu_low * 1 + mu_mid * 2 + mu_high * 3) * weight
    return total_score

# 原始总评分
original_score = calculate_total_score(original_data_2022)

# 计算每种策略组合的总评分
combination_scores = {}
for combination_name, policies in strategy_combinations.items():
    modified_data = original_data_2022.copy()
    for policy in policies:
        changes = strategies[policy]
        for indicator, factor in changes.items():
            modified_data[indicator] *= factor
    combination_scores[combination_name] = calculate_total_score(modified_data)

# ====================== 7. Visualize Results ======================
# 策略组合名称
combination_names = list(combination_scores.keys())
# 策略组合得分
scores = [2.541132660444399, 2.613947324256009, 2.7207545968438167, 2.8227438036185306, 2.9831788950327]


# 绘制柱状图
plt.figure(figsize=(12, 6))
bars = plt.bar(["1+2","3+4","2+4+5","1+2+4","1+3+5"], scores, color=['#ABC6E4', '#C39398', '#FCDABA', '#A7D2BA', '#D0CADE'])

# 添加数据标签
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2., height,
            f'{height:.4f}', ha='center', va='bottom')

# 添加原始总评分线
plt.axhline(y=original_score, color='gray', linestyle='--', label='Original Score')

# 设置标题和标签
plt.title('Impact of Strategy Combinations on Total Score (2022)', fontsize=16)
plt.xlabel('Strategy Combination', fontsize=12)
plt.ylabel('Total Score', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.legend()

# 显示图表
plt.tight_layout()
plt.show()

# 打印结果
print(f"2022 Original Total Score: {original_score:.4f}")
for combination, score in combination_scores.items():
    print(f"{combination} Total Score: {score:.4f}")