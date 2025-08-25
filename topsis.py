import numpy as np

n = int(input())
m = int(input())
kind = input().split(" ")
A = np.zeros(shape=(n, m))
for i in range(n):
    A[i] = input().split(" ")
    A[i] = list(map(float, A[i]))
print("输入矩阵：\n{}".format(A))


def minTomax(maxx, x):
    x = list(x)
    ans = [[(maxx - e)] for e in x]
    return np.array(ans)


def midTomax(bestx, x):
    x = list(x)
    h = [abs(e - bestx) for e in x]
    M = max(h)
    if M == 0:
        M = 1
    ans = [[(1 - e / M)] for e in h]
    return np.array(ans)


def regTomax(lowx, highx, x):
    x = list(x)
    M = max(lowx - min(x), max(x) - highx)
    if M == 0:
        M = 1
    ans = []
    for i in range(len(x)):
        if x[i] < lowx:
            ans.append([(1 - (lowx - x[i]) / M)])
        elif x[i] > highx:
            ans.append([(1 - (x[i] - highx) / M)])
        else:
            ans.append([1])
    return np.array(ans)


X = np.zeros(shape=(n, 1))
for i in range(m):
    if kind[i] == "1":
        v = np.array(A[:, i])
    elif kind[i] == "2":
        maxA = max(A[:, i])
        v = minTomax(maxA, A[:, i])
    elif kind[i] == "3":
        best = eval(input('best='))
        v = midTomax(best, A[:, i])
    else:
        lowA = eval(input('a='))
        highA = eval(input('b='))
        v = regTomax(lowA, highA, A[:, i])
    if i == 0:
        X = v.reshape(-1, 1)
    else:
        X = np.hstack([X, v.reshape(-1, 1)])
print("处理之后的矩阵：\n{}".format(X))

X = X.astype('float')
for j in range(m):
    X[:, j] = X[:, j] / np.sqrt(sum(X[:, j] ** 2))
x_max = np.max(X, axis=0)
x_min = np.min(X, axis=0)
d_z = np.sqrt(np.sum(np.square((X - np.tile(x_max, (n, 1)))), axis=1))
d_f = np.sqrt(np.sum(np.square((X - np.tile(x_min, (n, 1)))), axis=1))
s = d_f / (d_f + d_z)
score = 100 * s / sum(s)
for i in range(len(score)):
    print(score[i])
