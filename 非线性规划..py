import numpy as np
from scipy.optimize import minimize,linprog
a=[1.25,8.75,0.5,5.75,3,7.25]
b=[1.25,0.75,4.75,5,6.5,7.75]
d=[3,5,4,7,6,11]
#(1)线性规划
x1,y1=5,1
x2,y2=2,7
disx1=[]
for i in range(len(a)):
    distance=np.sqrt((x1-a[i])**2+(y1-b[i])**2)
    disx1.append(distance)

disx2=[]
for i in range(len(a)):
    distance=np.sqrt((x2-a[i])**2+(y2-b[i])**2)
    disx2.append(distance)

f=disx1+disx2
A=[]
row1=[1]*6+[0]*6
row2=[0]*6+[1]*6
A.append(row1)
A.append(row2)
A=np.array(A)
b_constraints=[20,20]
eye1=np.eye(6)
eye2=np.eye(6)
A_eq=np.hstack([eye1,eye2])
b_eq=np.array(d)
bounds=[(0,None)]*12
result=linprog(f,A_ub=A,b_ub=b_constraints,A_eq=A_eq,b_eq=b_eq,bounds=bounds)
print("第一问：",result.x," ",result.fun,'\n')

#(2)非线性规划
def objective(x):
    f1=sum(np.sqrt((x[12]-a)**2+(x[13]-b)**2)*x[:6])
    f2=sum(np.sqrt((x[14]-a)**2+(x[15]-b)**2)*x[6:12])
    return f1+f2

def inequal_con(x):
    return np.array([20-sum(x[:6]),20-sum(x[6:12])])

def equal_con(x):
    A=[]
    for i in range(len(d)):
        A.append(x[i]+x[i+6]-d[i])
    return np.array(A)

cons=[{"type":"ineq","fun":inequal_con},{"type":"eq","fun":equal_con}]
bounds2=[(0,None)]*12+[(-np.inf,np.inf)]*4
x0_lp=np.hstack((result.x,[5,1,2,7]))
result2=minimize(fun=objective,x0=x0_lp,constraints=cons,bounds=bounds2)
print("第二问：",result2.x," ",result2.fun)