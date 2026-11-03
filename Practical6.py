import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsRegressor


E=np.array([[1],[2],[3],[4],[5],[6],[7]])
S=np.array([18000,22000,25000,30000,35000,38000,45000])

model=KNeighborsRegressor(n_neighbors=3)
model.fit(E,S)

experience=float(input("Enter employee experience in years: "))

new_employee=np.array([[experience]])
predicted_salary=model.predict(new_employee)

distance,indices=model.kneighbors(new_employee)

print("\n ---Employee Salary Prediction---")
print("Employee Experience:",experience,"years")
print("\n Nearest 3 Employees:")
for i in indices[0]:
    print("Experience:",E[i][0],"years","| Salary:Rs.",S[i])
print("\n Predicted Monthly Salary:Rs",round (predicted_salary[0],2))

plt.scatter(E[:,0],S,color="blue",label="Existing Employees")
plt.scatter(E[indices[0],0],S[indices[0]],color="green",s=120,label="3 Nearest Neighbors")
plt.scatter(experience,predicted_salary[0],color="red",marker="*",s=250,label="New Employee Prediction")
plt.legend()
plt.grid(True,linestyle="--",alpha=0.5)
plt.tight_layout()
plt.show()