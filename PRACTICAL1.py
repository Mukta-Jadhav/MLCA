import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: loading dataset
df = pd.read_csv("diabetes.csv")
# to print first 10 rows
print(df.head(5))
print("-------------------------------------------------------------")
# to print last 10 rows
print(df.tail(5))
# to print entire dataframe
# print(df.to_string())

# Step 2: Check Data Structure and missing values
print("-------------------------------------------------------------")
# summary including count of non-null entries and data type of each column.
df.info()
print("-------------------------------------------------------------")
# Returns the number of missing values per column
print(df.isnull().sum())
print("-------------------------------------------------------------")

# Step 3: show statistical summary and visualize outliers
print(df.describe())
# Visualize spread and detect outliers using matplotlib’s boxplot()
fig, axs = plt.subplots(len(df.columns), 1, figsize=(7, 18), dpi=100)
for i, col in enumerate(df.columns):
    axs[i].boxplot(df[col], orientation='horizontal')
    axs[i].set_ylabel(col)
plt.tight_layout()
plt.subplots_adjust(hspace=1.0)
plt.show()
print("----------------Remove Outliers-----------------------------")
# Step 4: Remove Outliers Using the Interquartile Range (IQR) Method
q1, q3 = np.percentile(df['Glucose'], [25, 75])
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
clean_df = df[(df['Glucose'] >= lower) & (df['Glucose'] <= upper)].copy()
print("Q1:", q1)
print("Q3:", q3)
print("IQR:", iqr)
print("LOWER:", lower)
print("UPPER:", upper)
print("Original shape:", df.shape)
print("Cleaned shape:", clean_df.shape)
percentage = ((len(df) - len(clean_df)) / len(df)) * 100
print("Percentage of outliers removed:", percentage)

print("----------Correlation analysis-----------------------------")



# Step 5: Correlation Analysis to understand features and the target variables (outcome)
corr = df.corr()
plt.figure(dpi=130)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.show()
print(corr['Outcome'].sort_values(ascending=False))

print("------------------------------------------------------------")
# Step 6: visualize the target variable distribution
plt.pie(clean_df['Outcome'].value_counts(), labels=['Diabetes', 'Not Diabetes'],
        autopct='%.f%%', shadow=True)
plt.title('Outcome Proportionality')
plt.show()