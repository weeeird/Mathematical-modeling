import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 定义非线性函数模型
def nonlinear_func(x, a, b, c):
    return a * np.exp(-b * x) + c

# 生成一些示例数据
x_data = np.linspace(0, 4, 50)
y_data = nonlinear_func(x_data, 2.5, 1.3, 0.5) + 0.2 * np.random.normal(size=len(x_data))

# 使用 curve_fit 进行非线性回归
params, covariance = curve_fit(nonlinear_func, x_data, y_data)

# 输出拟合参数
print("拟合参数:", params)

# 绘制原始数据和拟合曲线
plt.scatter(x_data, y_data, label='数据')
plt.plot(x_data, nonlinear_func(x_data, *params), 'r-', label='拟合曲线')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()