import numpy as np
import matplotlib.pyplot as plt
p=10000
r=1
x0,y0=1,1
n=0
plt.figure()
plt.xlabel('x')
plt.ylabel('y')
for i in range(p):
    px=np.random.rand()*2
    py=np.random.rand()*2
    if (px-x0)**2+(py-y0)**2<r**2:
        plt.plot(px,py,'.',color='b')
        n+=1
    else:
        plt.plot(px,py,'.',color='r')
plt.axis('equal')
plt.show()
s=(n/p)*4
print(s)
