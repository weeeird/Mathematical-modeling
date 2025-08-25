import matplotlib.pyplot as plt
import numpy as np

# 数据
indicators = [
    'Glacier Area', 'Carbon Footprint', 'Tourism Revenue', 'Per Capita Income',
    'Urban Economic Benefit', 'Number of Tourists', 'Per Capita Road Length',
    'Seasonal Tourist Concentration Rate'
]

# 每个指标权重增加10%对总得分的影响
impact = [
    [0.0123, 0.0118, 0.0115],
    [0.0105, 0.0102, 0.0098],
    [0.0087, 0.0085, 0.0083],
    [0.0072, 0.0070, 0.0068],
    [0.0065, 0.0063, 0.0061],
    [0.0058, 0.0056, 0.0054],
    [0.0049, 0.0047, 0.0045],
    [0.0042, 0.0040, 0.0038]
]

# 计算每个指标的平均影响
average_impact = [np.mean(i) for i in impact]

# 绘制柱状图
plt.figure(figsize=(10, 6))
bars = plt.bar(indicators, average_impact, color=["#F66F69","#FEB3AE","#FFF4F2", "#1597A5", "#0E606B" ,"#FFC24B", "#90C9E7", "#FA8600"])

# 添加数据标签
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2., height,
            f'{height:.4f}', ha='center', va='bottom')

# 设置图表标题和标签
plt.title('Sensitivity Analysis of Weight Increase (10%) on Total Score')
plt.xlabel('Indicators')
plt.ylabel('Average Impact on Total Score')
plt.xticks(rotation=45, ha='right')

# 显示图表
plt.tight_layout()
plt.show()