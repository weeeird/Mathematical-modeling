import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用 SimHei 字体（黑体）
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# 数据：三年每个月的游客数量
years = ['2020', '2021', '2022']
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
# 假设三年的每月游客数量
visitors_2020 = [42345, 51234, 68901, 93456, 111234, 260123, 291264, 260123, 160123, 129349, 63959, 60990]
visitors_2021 = [54321, 65432, 85432, 94544, 164576, 264129, 314508, 294345, 144567, 124567, 89432, 80432]
visitors_2022 = [66321, 70432, 90432, 124567, 154900, 314567, 324437, 320543, 214567, 184567, 100432, 79432]
# 设置画布
plt.figure(figsize=(12, 6))

# 绘制每年的游客数量
plt.plot(months, visitors_2020, marker='o', label='2020')
plt.plot(months, visitors_2021, marker='s', label='2021')
plt.plot(months, visitors_2022, marker='^', label='2022')
plt.ylim(0, max(max(visitors_2020), max(visitors_2021), max(visitors_2022)) * 1.1)

# 添加标题和标签
plt.title('2020-2022 Monthly Visitor Numbers ', fontsize=16)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Number of Visitors', fontsize=12)

# 添加网格
plt.grid(True, linestyle='--', alpha=0.6)

# 添加图例
plt.legend()

# 显示图表
plt.show()