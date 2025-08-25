import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 生成示例数据
np.random.seed(42)
n_samples = 100  # 样本数量
n_features = int(input("自变量数量:"))   # 自变量数量

# 生成自变量 (特征)
X = np.random.rand(n_samples, n_features) * 10  # 3个特征，范围 [0, 10)

# 生成因变量 (目标值)
true_coefficients = np.array([3.5, -2.0])  # 真实系数
intercept = 5.0  # 截距
y = np.dot(X, true_coefficients) + intercept + np.random.randn(n_samples) * 2  # 添加噪声

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 创建线性回归模型
model = LinearRegression()

# 训练模型
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 输出模型参数
print("真实系数:", true_coefficients)
print("估计系数:", model.coef_)
print("真实截距:", intercept)
print("估计截距:", model.intercept_)

# 评估模型
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"均方误差 (MSE): {mse:.2f}")
print(f"决定系数 (R^2): {r2:.2f}")

# 可视化结果（仅适用于部分特征）
if n_features == 1:
    plt.scatter(X_test, y_test, color='blue', label='真实值')
    plt.plot(X_test, y_pred, color='red', label='预测值')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.title('多元线性回归')
    plt.show()
elif n_features==2:
    # 生成网格数据用于绘制回归平面
    x1_grid, x2_grid = np.meshgrid(np.linspace(0, 10, 20), np.linspace(0, 10, 20))
    y_grid = model.coef_[0] * x1_grid + model.coef_[1] * x2_grid + model.intercept_

    # 创建三维图形
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制原始数据点
    ax.scatter(X[:,0], X[:,1], y, c='blue', label='数据点')

    # 绘制回归平面
    ax.plot_surface(x1_grid, x2_grid, y_grid, color='red', alpha=0.5, label='回归平面')
    # 设置坐标轴标签
    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('y')

    # 设置标题和图例
    plt.title('两个自变量的线性回归与三维网格图')
    ax.legend()

    # 显示图形
    plt.show()
else:
    print("特征数量 > 1，无法直接可视化。")