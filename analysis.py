import numpy as np
import pandas
import matplotlib

A = np.array([[1, 2, 3, 5], [1 / 2, 1, 1 / 2, 2], [1 / 3, 2, 1, 2], [1 / 5, 1 / 2, 1 / 2, 1]])
n = A.shape[0]
val, vec = np.linalg.eig(A)
Max = max(val)
CI = (Max - n) / (n - 1) 
RI = [0, 0.0001, 0.52, 0.89, 1.12, 1.26, 1.36, 1.41, 1.46, 1.49, 1.52, 1.54, 1.56, 1.58, 1.59]
CR = CI / RI[n - 1]
print("CI=", CI)
print("CR=", CR)
if CR < 0.10:
    print("yes")
else:
    print("no")
