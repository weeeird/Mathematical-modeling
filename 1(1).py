import numpy as np

# 输入数据：每月游客人数（单位：万人次）
monthly_visitors = [60, 90, 80, 110, 135, 165, 200, 225, 170, 115, 205, 230]

# 计算全年总游客人数
total_visitors = sum(monthly_visitors)

# 计算每月游客比例
monthly_proportions = [visitors / total_visitors for visitors in monthly_visitors]

# 计算每月比例与均匀分布的偏差
uniform_proportion = 1 / 12  # 均匀分布下的每月期望比例
deviations = [proportion - uniform_proportion for proportion in monthly_proportions]

# 计算偏差的平方
squared_deviations = [deviation**2 for deviation in deviations]

# 计算偏差平方的总和
sum_squared_deviations = sum(squared_deviations)

# 计算 SCI
sci = np.sqrt(sum_squared_deviations)

# 输出结果
print(f"全年总游客人数: {total_visitors} 万人次")
print(f"每月游客比例: {monthly_proportions}")
print(f"每月比例与均匀分布的偏差: {deviations}")
print(f"偏差的平方: {squared_deviations}")
print(f"偏差平方的总和: {sum_squared_deviations}")
print(f"季节性集中指数 (SCI): {sci:.4f}")