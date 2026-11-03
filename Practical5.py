import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

employee_data = {'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                 'Age': [22, 23, 24, 26, 29, 30, 31, 32, 34, 37,
                         38, 39, 40, 41, 42, 43, 44, 50, 52, 55],
                 'PerformanceScore': [40, 46, 55, 65, 70, 68, 72, 76, 79, 88,
                                      82, 84, 86, 89, 90, 90, 91, 93, 95, 97]}
df = pd.DataFrame(employee_data)
print("Employee Dataset:")
print(df)

df['Salary']=(5000+4000*df['Experience']+300*df['Age']+500*df['PerformanceScore'])
X=df[['Experience','Age','PerformanceScore']]
y=df['Salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
model = LinearRegression()
model.fit(X_train, y_train)

print("\nIntercept:",round(model.intercept_,2))
print("Coefficient:")
for feature,coefficient in zip(model.coef_,model.coef_):
    print(feature,":",round(coefficient,2))

print("\nMultiple Linear Regression Equation:")
print(f"Salary={model.intercept_:.2f}"f"+({model.coef_[0]:.2f}*Experience)"f"+({model.coef_[1]:.2f}*Age)"
      f"+({model.coef_[0]:.2f}*PerformanceScore)")


y_pred = model.predict(X_test)
print("\nPredicted Salaries:")
for actual, predicted in zip(y_test, y_pred):
    print("Actual Salary:", actual,
          " Predicted Salary:", round(predicted, 2))


experience = float(input("Enter Experience (years): "))
age = float(input("Enter Age: "))
performance = float(input("Enter Performance Score (0-100): "))

new_employee = pd.DataFrame({'Experience': [experience], 'Age': [age], 'PerformanceScore':
[performance]})
predicted_salary = model.predict(new_employee)

print("\nNew Employee Details:")
print(new_employee)
print("\nPredicted Salary: ₹",round(predicted_salary[0], 2))

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111,projection='3d')

ax.scatter(X_test['Experience'], X_test['PerformanceScore'], y_test, color='green', label='Actual Salary')

x1_range = np.linspace(X_test['Experience'].min(), X_test['Experience'].max(),50)
x2_range = np.linspace(X_test['PerformanceScore'].min(),X_test['PerformanceScore'].max(), 50)


x1, x2 = np.meshgrid(x1_range, x2_range)


average_age = X_test['Age'].mean()
grid_data = pd.DataFrame({'Experience': x1.ravel(),
                         'Age': average_age, 'PerformanceScore': x2.ravel()})
# Predict salaries
z = model.predict(grid_data).reshape(x1.shape)

# Regression plane
ax.plot_surface(x1, x2, z, alpha=0.5)


new_salary = predicted_salary[0]

ax.scatter(experience, performance, new_salary, color='blue', s=150, marker='*', label='New Employee Prediction')


ax.text(experience, performance, new_salary, f'  New Employee\n  Salary = ₹{new_salary: .2f}',fontsize=10)


ax.set_xlabel('Experience (Yrs.)')
ax.set_ylabel('Performance Score')
ax.set_zlabel('Salary (₹)')
ax.set_title('Multiple Linear Regression - Employee Salary Prediction')
ax.legend()
plt.show()    