import numpy as np
import matplotlib.pyplot as plt

class SimpleLinearRegression:
    def __init__(self):
        self.coefficients = None
        self.intercepts = None
        self.r2score = None
        self.salary_pred=None

    def fit(self,experience,salary):
        n=len(experience)
        experience_b=np.c_[np.ones((n,1)), experience]
        self.coefficients_=np.linalg.inv(experience_b.T.dot(experience_b)).dot(experience_b.T).dot(salary)

        self.intercepts_=self.coefficients_[0]

        self.salary_pred=experience_b.dot(self.coefficients_)

        self.r2score_=1-(np.sum((salary-self.salary_pred)**2)
                         /np.sum((salary-np.mean(salary))**2)
                         )

    def predict(self,experience):
        experience_b=np.c_[np.ones((len(experience),1)), experience]
        return experience_b.dot(self.coefficients_)

experience = np.array([1, 3, 5, 7, 8, 10, 12, 15, 18, 20]).reshape(-1, 1)
salary = np.array([25000, 35000, 45000, 60000, 70000, 90000, 105000, 120000, 140000, 160000])

slr=SimpleLinearRegression()
slr.fit(experience,salary)

print("Simple Linear Regression")
print("------------------------------------------")
print(f"Intercept: {slr.intercepts_:.2f}")
print(f"Coefficients: {slr.coefficients_[1]:.2f}")
print(f"R2 score: {slr.r2score_:.2f}")

print(f"\nRegression Equation:"
      f"\nSalary={slr.intercepts_:.2f}+"
      f"({slr.coefficients_[1]:.2f}*Experience)")

new_experience=np.array([6,10,12]).reshape(-1,1)
predicted_salary=slr.predict(new_experience)
print("\nPredicted Salary:")

for exp,sal in zip(new_experience.flatten(),predicted_salary):
    print(f"{exp}years experience:Rs{sal:.2f}")

plt.scatter(experience,salary,color='green',label='Actual Salary')
plt.plot(experience,slr.salary_pred,color='blue',label='Regression Equation')
plt.xlabel('Experience (Years)')
plt.ylabel('Salary (Rs)')
plt.legend()
plt.grid(True)
plt.show()