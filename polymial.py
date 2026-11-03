import numpy as np
import pandas as pd
import matplotlib.pyplot as mtp
from sklearn.linear_model import LinearRegression

df=pd.read_csv('Position1.csv')
print(df)

x=df[['level']]
y=df.salary

lin_regs=LinearRegression()
lin_regs.fit(x,y)

from sklearn.preprocessing import PolynomialFeatures
poly_reg=PolynomialFeatures(degree=3)
x_poly=poly_reg.fit_transform(x)
lin_reg_2=LinearRegression()
lin_reg_2.fit(x_poly,y)

mtp.scatter(x, y,color='blue')
mtp.plot(x, lin_reg_2.predict(x_poly), color='red')
mtp.title("Buff detection model (Polynomial Regression)")
mtp.xlabel("Position level")
mtp.ylabel("Salary")
mtp.show()

lin_pred=lin_regs.predict([[6]])
print(lin_pred)

new_level=np.array([[6]])
poly_pred=lin_reg_2.predict(poly_reg.fit_transform([new_level]))
print(poly_pred)