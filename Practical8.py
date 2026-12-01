import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

data=pd.DataFrame({"YearsExperience":[1.1,1.3,1.5,2.0,2.2,2.9,3.0,3.2,3.2,3.7,3.9,4.0,
                                      4.0,4.1,4.5,4.9,5.1,5.3,5.9,6.0,6.8,7.1,7.9,
                                      8.2,8.7,9.0,9.5,9.6,10.3,10.5],
                   "Salary":[39343,46205, 37731, 43525, 39891, 56642, 60150, 54445,
                             64445, 57189,63218, 55794, 56957, 57081, 61111, 67938,
                             66029, 83088, 81363, 93940,91738, 98273, 101302, 113812,
                             109431, 105582, 116969, 112635, 122391, 121872]})

print("First 5 rows of dataset:")
print(data.head())
print("\n Dataset shape:", data.shape)
print("\n Statistical Summary:")
print(data.describe())

X=data[["YearsExperience"]].values
y=data["Salary"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n Training sample:{len(X_train)}, test sample:{len(X_test)}")

rf_model=RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred=rf_model.predict(X_test)

comparison=pd.DataFrame({"Experience":X_test.flatten(),
                         "Actual Salary":y_test,
                         "Predicted Salary":np.round(y_pred,2)})
print("\n Actual Vs Predicted Salary:")
print(comparison.to_string(index=False))

mae=mean_absolute_error(y_test, y_pred)
mse=mean_squared_error(y_test, y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Absolute Error(MAE)    :{mae:.2f}")
print(f"Mean Squared Error(MSE)     :{mse:.2f}")
print(f"Root Mean Squared Error(RMSE)     :{rmse:.2f}")
print(f"R^2 Score:    {r2:.4f}")

new_exp=np.array([[2.5],[5.0],[7.5],[11.0]])
new_pred=rf_model.predict(new_exp)
print("\nSalary Prediction for New Employees: ")
for exp, sal in zip(new_exp.flatten(), new_pred):
    print(f"Experience={exp:>4}years->Predicted Salary={sal:,.2f}")

try:
    years = float(input("\nEnter Years of Experience to predict salary:"))
    print(f"Predicted Salary:Rs.{rf_model.predict([[years]])[0]:,.2f}")
except (ValueError, EOFError):
    print("Skipped user input.")

X_grid=np.arange(X.min(),X.max(),0.01).reshape(-1,1)

plt.figure(figsize=(9,5))
plt.scatter(X_train,y_train,color="steelblue",label="Training data")
plt.scatter(X_test,y_test,color="red",label="Testing data")
plt.plot(X_grid,rf_model.predict(X_grid),color="green",label="Random Forest Model")
plt.title("Salary Vs Experience (Random Forest Regression)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("rf_salary_plot.png",dpi=120)
plt.show()
