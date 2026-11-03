import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor,plot_tree
from sklearn.metrics import mean_squared_error,r2_score

from PRACTICAL4 import new_experience

X=np.array([[1], [2], [3], [4], [5],[6], [7], [8], [9], [10]])
y=np.array([20,25,30,35,45,50,60,65,75,90])

model=DecisionTreeRegressor(max_depth=3,random_state=42)
model.fit(X,y)

new_experience=np.array([[3],[6],[8],[11]])
predictions=model.predict(new_experience)

print("Decision Tree Regression Results")
for exp,salary in zip (new_experience,predictions):
    print(f"Experience:{exp[0]}years,"f"Predicted Salary:Rs.{salary*1000:.0f}")


y_pred=model.predict(X)
mse=mean_squared_error(y,y_pred)
r2=r2_score(y,y_pred)

print("\n Model Evaluation")
print("Mean Squared Error:",round(mse,2))
print("R^2 Score:",round(r2,3))

X_plot=np.arange(1,12).reshape(-1,1)
y_plot=model.predict(X_plot)
plt.scatter(X,y,color="blue",label="Actual Salary")
plt.plot(X_plot,y_plot,color="red",marker="o",label="Predicted Salary")

plt.xlabel("Years of Experiencce")
plt.ylabel("Salary(in thousands of Rs.)")
plt.title("Decision Tree Regression -Employee Salary")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(14,7))
plot_tree(model,feature_names=["Experience"],filled=True,rounded=True)
plt.title("Decision Tree Regression Structure")
plt.show()
