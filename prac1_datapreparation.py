# 1. Import pandas for table-like data manipulation (standard in data science)
import pandas as pd  # pandas makes it easy to load, clean, and process CSV/Excel/tabular data[1][2]

# 2. Import train_test_split to split data for train/test (model validation)
from sklearn.model_selection import train_test_split  # This is a must for fair ML evaluation

# 3. Load CSV data into a pandas DataFrame (like a spreadsheet in Python)
df = pd.read_csv('heart.csv')  # Replace with actual filename/path if different

# a) Find shape: shows how many patients and features are present
total_rows, total_cols = df.shape
print(f'Shape of the dataset (rows, columns): {df.shape}')

# b) Find missing values: essential to spot incomplete data which can cause errors later
print('\nMissing values in each column:')
print(df.isnull().sum())

# c) Data types: tells if the data in each column is number, decimal, or text
print('\nData types of each column:')
print(df.dtypes)

# d) Number of zeros: in medical datasets, zeros can sometimes mean missing/invalid values
print('\nNumber of zeros in each column:')
print((df == 0).sum())

# e) Mean age: gives a sense of the average patient profile
print('\nMean age of patients:')
print(df['Age'].mean())

# f) Extract selected columns (important features): simplifies dataset for modeling
selected_columns = ['Age', 'Sex', 'ChestPain', 'RestBP', 'Chol']
filtered_data = df[selected_columns]

# Split data into 75% train, 25% test for generalization check
# random_state ensures you (or examiner) get consistent splits for fairness
train, test = train_test_split(filtered_data, test_size=0.25, random_state=42)
print('\nTraining set shape:', train.shape)
print('Testing set shape:', test.shape)

# --- Confusion Matrix scenario (for a COVID classification task)
# Given: 100 predicted COVID+, 45 actual positives among those, 50 actual positives overall, 500 patients
TP = 45   # True Positives: tested COVID+ AND actually COVID+
FP = 100 - 45  # False Positives: tested COVID+, actually COVID-
FN = 50 - 45   # False Negatives: tested COVID-, actually COVID+
TN = 500 - 100 - FN  # True Negatives: remaining patients (tested COVID-, actually COVID-)

print('\nConfusion Matrix values:')
print(f'TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}')

# Calculate and print standard classification metrics
accuracy = (TP + TN) / 500
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1 = 2 * (precision * recall) / (precision + recall)

print(f'Accuracy: {accuracy:.2f}')
print(f'Precision: {precision:.2f}')
print(f'Recall: {recall:.2f}')
print(f'F1 Score: {f1:.2f}')
