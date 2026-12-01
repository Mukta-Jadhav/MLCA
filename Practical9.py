import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

X = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75,
              3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.5]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1])

print("Total students:", len(y))
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Training Students:", len(y_train))
print("Testing Students:", len(y_test))

model = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
model.fit(X_train, y_train)

w = model.coef_[0][0]
b = model.intercept_[0]
print("\nLearned Logistic Regression Model")
print(f"P(Pass) = 1 / (1 + exp(-({w:.4f} * hours + ({b:.2f}))))")

boundary = -b / w
print(f"Decision Boundary = {boundary:.2f} hours")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nTest Data Prediction")
print("Hours | Actual | Probability | Prediction")
print("-----------------------------------------")
for h, actual, prob, pred in zip(X_test.ravel(), y_test, y_prob, y_pred):
    result = "PASS" if pred == 1 else "FAIL"
    print(f"{h:5.2f} | {actual:6d} | {prob:10.2%} | {result}")

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Performance")
print("---------------------------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("\nConfusion Matrix")
print("             Predicted")
print("             Fail Pass")
print(f"Actual Fail  {cm[0, 0]:3d}  {cm[0, 1]:3d}")
print(f"Actual Pass  {cm[1, 0]:3d}  {cm[1, 1]:3d}")

print("\nClassification Report")
print(classification_report(y_test, y_pred, labels=[0, 1], target_names=["Fail", "Pass"], zero_division=0))

# FIX 1: Use .predict() instead of .predict_proba() for new_pred
new_students = np.array([[1.0], [2.5], [3.5], [6.0]])
new_prob = model.predict_proba(new_students)[:, 1]
new_pred = model.predict(new_students)

print("\nPrediction For New Students")
for h, prob, pred in zip(new_students.ravel(), new_prob, new_pred):
    result = "PASS" if pred == 1 else "FAIL"
    print(f"{h:4.1f} hours -> {prob:.2%} probability of passing -> {result}")

# Plot 1: Logistic Regression Curve
xs = np.linspace(0, 6.5, 200).reshape(-1, 1)
probability_curve = model.predict_proba(xs)[:, 1]

plt.figure(figsize=(9, 5))
plt.scatter(X_train.ravel(), y_train, label="Training Data", marker="o")
plt.scatter(X_test.ravel(), y_test, label="Test Data", marker="s")
plt.plot(xs, probability_curve, label="Logistic Regression Curve")
plt.axhline(0.5, linestyle="--", label="0.5 Probability Threshold")
plt.axvline(boundary, linestyle=":", label=f"Decision Boundary ({boundary:.2f} hours)")
plt.xlabel("Hours Studied")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression - Student Pass/Fail Prediction")
plt.ylim(-0.1, 1.1)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Logistic_Regression.png", dpi=120, bbox_inches="tight")
plt.show()

# FIX 2: Create fig and axes before plotting the confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=[0, 1], display_labels=["Fail", "Pass"], cmap="Blues", colorbar=False, ax=axes[0]
)
axes[0].set_title("Test Data (4 Students)")

y_all_pred = model.predict(X)
ConfusionMatrixDisplay.from_predictions(
    y, y_all_pred, labels=[0, 1], display_labels=["Fail", "Pass"], cmap="Blues", colorbar=False, ax=axes[1]
)
axes[1].set_title("Entire Dataset (20 Students)")

fig.suptitle("Confusion Matrix - Logistic Regression")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.show()












