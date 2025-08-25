import numpy as np
A=np.array([[55,24,10],[65,38,22],[75,40,18],[100,50,20]])
Mean=np.mean(A,axis=0)
A_norm=A/Mean
print(A_norm)
Y=A_norm[:,0]
X=A_norm[:,1:]
absA=np.abs(X-np.tile(Y.reshape(-1,1),(1,X.shape[1])))
a=np.min(absA)
b=np.max(absA)
rho=0.5
gamma=(a+b*rho)/(absA+rho*b)
print(np.mean(gamma,axis=0))
