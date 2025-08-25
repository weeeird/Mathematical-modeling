import numpy as np
from matplotlib import pyplot as plt
def mylog(p):
    n=len(p)
    lnp=np.zeros(n)
    for i in range(n):
        if p[i]==0:
            lnp[i]=0
        else:
            lnp[i]=np.log(p[i])
    return lnp
X=np.array([[20,224,1/10.2,98],[10,30,0.4,99.4],[5,67,0.2,98.6]])
X=X.T
price=np.array([24995,35248,45652])
Z=X/np.sqrt(np.sum(X*X,axis=0))
print(Z)
n,m=Z.shape
D=np.zeros(m)
for i in range(m):
    x=Z[:,i]
    p=x/np.sum(x)
    e=-np.sum(p*mylog(p))/np.log(n)
    D[i]=1-e
W=D/np.sum(D)
P=X/np.sum(X,axis=0)
E=np.sum(W*P,axis=0) 
price=price/np.sum(price)
Rec=E/price
print(Rec)
cat=np.array(['SSS','AUR','AUV'])
plt.bar(cat,Rec)
plt.xlabel('categories')
plt.ylabel('Score')
plt.show()


