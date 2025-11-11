import pandas as pd
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, ConfusionMatrixDisplay
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
from sklearn.preprocessing import Binarizer

# Load data
df = pd.read_csv('Admission_Predict.csv')

# Check data structure
print("Columns:", df.columns)
print("Shape:", df.shape)
print(df.head())

# Drop Serial No. column (not useful for prediction)
df = df.drop('Serial No.', axis=1)

# Binarize 'Chance of Admit' column: > 0.75 → 1 (admitted), else 0 (not admitted)
bi = Binarizer(threshold=0.75)
df['Chance of Admit '] = bi.fit_transform(df[['Chance of Admit ']])

# Separate features and target
x = df.drop('Chance of Admit ', axis=1)
y = df['Chance of Admit '].astype(int)

# Check target distribution
print("\nTarget distribution:")
print(y.value_counts())

# Train-test split (75% train, 25% test)
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.25)

# Build and train Decision Tree Classifier
classifier = DecisionTreeClassifier(random_state=0, max_depth=5)  # Limit depth to avoid overfitting
classifier.fit(x_train, y_train)

# Make predictions
y_pred = classifier.predict(x_test)

# Create results DataFrame
result = pd.DataFrame({
    'actual': y_test,
    'predicted': y_pred
})
print("\nSample predictions:")
print(result.head(10))

# Confusion Matrix
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title('Decision Tree - Confusion Matrix')
plt.show()

# Model Evaluation
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualize Decision Tree Structure
plt.figure(figsize=(20, 10))
plot_tree(classifier, 
          feature_names=x.columns,                    # Show actual column names
          class_names=['Not Admitted', 'Admitted'],  # Show class labels
          fontsize=10, 
          filled=True,                                # Color nodes by class
          rounded=True)                               # Round node boxes
plt.title('Decision Tree Structure')
plt.show()
