import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller

# 示例数据
# data = pd.Series([i + np.random.normal(0, 1) for i in range(100)], index=pd.date_range('2020-01-01', periods=100))
# data.plot(title="Time Series Data")
# plt.show()

data = pd.read_csv('kh_spots.csv')
print(data.head())
plt.plot(data['Ymd'][:100],data[' qu '][:100])
plt.show()
data=pd.Series(np.array(data[' qu '][:1000]),index=data['Ymd'][:1000])

# 检查平稳性
def check_stationarity(series):
    result = adfuller(series)
    print('ADF Statistic: %f' % result[0])
    print('p-value: %f' % result[1])
    print('Critical Values:')
    for key, value in result[4].items():
        print('\t%s: %.3f' % (key, value))
    if result[1] <= 0.05:
        print("数据是平稳的")
    else:
        print("数据是非平稳的")

check_stationarity(data)

# 如果数据不平稳，进行差分处理
# data_diff = data.diff().dropna()
# data_diff.plot(title="Differenced Time Series Data")
# plt.show()

# check_stationarity(data_diff)

# ACF和PACF图
plot_acf(data)
plot_pacf(data)
plt.show()

# 训练ARIMA模型
model = ARIMA(data, order=(0, 0, 1))  #p,d,q需要手动输入
model_fit = model.fit()
print(model_fit.summary())

# 预测
forecast = model_fit.forecast(steps=100)
print(forecast)
data.index = pd.to_datetime(data.index)
#可视化预测结果
plt.plot(data, label='Original Data')
plt.plot(pd.date_range(data.index[-1], periods=101, freq='D')[1:], forecast, label='Forecast')
plt.legend()
plt.show()

# 残差分析
residuals = pd.DataFrame(model_fit.resid)
residuals.plot(title="Residuals")
plt.show()
residuals.plot(kind='kde', title='Residuals Density')
plt.show()
print(residuals.describe())