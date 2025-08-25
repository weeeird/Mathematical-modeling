import numpy as np
import matplotlib.pyplot as plt
n=100000
a=0
b=0
for i in range(n):
    x=np.random.randint(1,4)
    y=np.random.randint(1,4)
    if x==y:
        a+=1
    else:
        b+=1
print("不改选：\n",a/n)
print("改选：",b/n)
