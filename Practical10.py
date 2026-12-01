import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report,     ConfusionMatrixDisplay)

data = {"Product":["Mouse", "Keyboard", "USB Drive", "Headphone","Speaker", "Webcam","Mouse Pad", "USB Hub","Power Bank", "Calculator", "Smartwatch",
                        "Tablet", "Printer", "Monitor","Router", "External HDD", "Gaming Mouse","Bluetooth Speaker", "Webcam Pro","SSD","Laptop", "Smartphone",
                        "Gaming Laptop", "DSLR Camera", "Premium Tablet", "MacBook","4K Monitor", "Mirrorless Camera","Flagship Phone","Workstation"],
        "Price": [500, 700, 900, 1100, 1300,1500, 800, 1200, 1000, 1400, 2500, 3000, 3500, 4000, 4500,5000, 2800, 3800,4200, 4800,6000, 7000, 8000, 9000, 10000,
                  12000, 7500, 8500, 11000, 9500],
        "Rating": [3.2, 3.5, 3.8, 3.4, 3.9,3.6, 4.0, 3.7, 3.3, 4.1,  3.8, 4.0, 4.2, 3.9, 4.1,4.3, 4.2, 4.4, 4.0, 4.2,
                   4.2, 4.5, 4.6, 4.4, 4.7,4.8, 4.7, 4.5, 4.9, 4.6],
        "Category": ["Budget", "Budget", "Budget", "Budget", "Budget","Budget", "Budget", "Budget", "Budget", "Budget","Mid-Range",
                     "Mid-Range", "Mid-Range","Mid-Range","Mid-Range", "Mid-Range","Mid-Range", "Mid-Range", "Mid-Range","Mid-Range","Premium",
                     "Premium", "Premium", "Premium","Premium", "Premium", "Premium", "Premium","Premium", "Premium"] }

df = pd.DataFrame(data)
print("Product Dataset:")
print(df.to_string(index=False))
print("\nDataset Shape:", df.shape)
print("\nCategory Distribution:")
print(df["Category"].value_counts())
X = df[["Price", "Rating"]]
y = df["Category"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)
print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = SVC(kernel="linear",C=1.0,random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
results = pd.DataFrame({     "Actual Category": y_test.values,     "Predicted Category": y_pred })
print("\nActual vs Predicted Results:")
print(results.to_string(index=False))
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
class_names = ["Budget", "Mid-Range", "Premium"]
cm = confusion_matrix(y_test,y_pred,labels=class_names)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test,y_pred,labels=class_names,zero_division=0))
new_products = pd.DataFrame({"Price": [1000, 3500, 9000, 5500], "Rating": [3.8, 4.2, 4.7, 4.0]})
new_products_scaled = scaler.transform(new_products)
new_products["Predicted Category"] = model.predict(new_products_scaled)
print("\nNew Product Predictions:")
print(new_products.to_string(index=False))
plt.figure(figsize=(7, 5))
category_counts = df["Category"].value_counts().reindex(class_names, fill_value=0)
plt.bar(category_counts.index, category_counts.values)
plt.xlabel("Product Category")
plt.ylabel("Number of Products")
plt.title("Product Category Distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("product_category_distribution.png", dpi=120)
plt.show()
plt.figure(figsize=(9, 5))
for category in class_names:
    subset = df[df["Category"] == category]
plt.scatter(subset["Price"], subset["Rating"], label=category, s=70)
plt.xlabel("Product Price (Rs.)")
plt.ylabel("Customer Rating")
plt.title("Product Classification using SVM")
plt.legend(title="Product Category")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("product_svm_classification.png", dpi=120)
plt.show()
disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=class_names)
disp.plot(cmap="Blues", values_format="d")
plt.title("SVM Product Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("product_svm_confusion_matrix.png", dpi=120)
plt.show()