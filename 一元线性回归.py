import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 生成示例数据
np.random.seed(42)
x = np.random.rand(100, 1) * 10  # 自变量 (100个样本)
y = 2.5 * x + 1.0 + np.random.randn(100, 1) * 2  # 因变量 (带有噪声)

# 创建线性回归模型
model = LinearRegression()

# 拟合模型
model.fit(x, y)

# 获取回归系数和截距
slope = model.coef_[0][0]  # 斜率
intercept = model.intercept_[0]  # 截距
print(f"回归方程: y = {slope:.2f}x + {intercept:.2f}")

# 预测
y_pred = model.predict(x)

# 绘制结果
plt.scatter(x, y, color='blue', label='数据点')
plt.plot(x, y_pred, color='red', label='拟合直线')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('一元线性回归')
plt.show()