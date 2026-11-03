# KNN regression algorithm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

# Create the employee dataset, E represents experience in years
E = np.array([[1], [2], [3], [4], [5], [6], [7]])
# S represents monthly salary in rupees
S = np.array([18000, 22000, 25000, 30000, 35000, 38000, 45000])
# Choose K = 3
model = KNeighborsRegressor(n_neighbors=3)
# Fit the model using employee data
model.fit(E, S)
# Enter the experience of a new employee
experience = float(input("Enter employee experience in years: "))
# Predict the monthly salary
new_employee = np.array([[experience]])
predicted_salary = model.predict(new_employee)

# Find the nearest 3 employees
distances, indices = model.kneighbors(new_employee)

# Display the results
print("\n--- Employee Salary Prediction ---")
print("Employee Experience:", experience, "years")
print("\n Nearest 3 Employees:")
for i in indices[0]:
    print("Experience:", E[i][0], "years", "| Salary: Rs.", S[i])
print("\nPredicted Monthly Salary: Rs.", round(predicted_salary[0], 2))

# Plot all existing employees
plt.scatter(E[:, 0], S, color="blue", label="Existing Employees")
# Highlight the 3 nearest employees
plt.scatter(E[indices[0], 0], S[indices[0]], color="green", s=120, label="3 Nearest Neighbors")
# Plot the new employee at the predicted salary
plt.scatter(experience, predicted_salary[0], color="red", marker="*", s=250,
            label="New Employee Prediction")
# Add a label for the predicted salary
plt.annotate(f"Predicted Salary: Rs. {predicted_salary[0]:.0f}",
             (experience, predicted_salary[0]), xytext=(10, 15), textcoords="offset points")
plt.xlabel("Experience (Years)")
plt.ylabel("Monthly Salary (Rs.)")
plt.title("KNN Regression: Employee Salary Prediction")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()