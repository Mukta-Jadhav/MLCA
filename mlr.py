import pandas as pd
import numpy as np
from sklearn import linear_model
import seaborn as sns
import matplotlib.pyplot as plt

df=  pd.read_csv("mlr.csv")
print(df)
x=df[['Area','Rooms','Parking','Amenities','Location_Score']]
print(x)
y=df.price1
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split ( x, y, test_size=0.2, random_state=42)
print(x_train)
print(x_test)
print(y_train)
print(y_test)
reg=linear_model.LinearRegression()
#df[['area','rooms','age']]
reg.fit(x_train,y_train)
print(reg.coef_)
print(reg.intercept_)