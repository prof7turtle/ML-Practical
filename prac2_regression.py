import pandas as pd             # For loading and handling CSV data
import numpy as np              # For numerical operations
import seaborn as sns           # For improved visualizations (optional)
import matplotlib.pyplot as plt # For plotting graphs

# 1. Load the dataset
# Reads the CSV file with year-wise temperature data into a DataFrame
df = pd.read_csv('Temperatures.csv')
print(df.head())               # Prints the top 5 rows for a quick look at the data

# 2. Extract 'YEAR' as x (feature), and 'ANNUAL' as y (target)
x = df['YEAR']                 # x: array of years (e.g., 1901, 1902, ...)
y = df['ANNUAL']               # y: array of annual average temperatures

# 3. Reshape x for sklearn regression (must be 2D array)
x = x.values                   # Converts pandas Series to numpy array
x = x.reshape(117, 1)          # Makes x shape (117, 1), required by sklearn
print(x.shape)                 # Should output: (117, 1)

# 4. Train Linear Regression model
from sklearn.linear_model import LinearRegression
regressor = LinearRegression() # Creates a Linear Regression object
regressor.fit(x, y)            # Fits the model to year & temperature data

# 5. Make prediction for a new year (e.g., 2025)
pred_2025 = regressor.predict([[2025]]) # Predict the average temperature for 2025
print("Predicted temperature for 2025:", pred_2025[0])

# 6. Predict for all given years in the dataset
y_pred = regressor.predict(x)  # Predicted temperatures for all input years

# 7. Model Evaluation using Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print("Mean Absolute Error:", mean_absolute_error(y, y_pred))      # Measures average error size
print("Mean Squared Error:", mean_squared_error(y, y_pred))        # Measures error variability
print("R-Squared:", r2_score(y, y_pred))                          # R^2: how much variance is explained

# 8. Visualization (scatter plot and regression line)
plt.scatter(x, y, label='Actual Value', color='r')                 # Actual (YEAR, ANNUAL) points
plt.plot(x, y_pred, label='Predicted', color='blue')               # Regression (predicted) line
plt.xlabel('Year')
plt.ylabel('Annual Temperature (°C)')
plt.title('Linear Regression: YEAR vs ANNUAL Temperature')
plt.legend()
plt.show()

# 9. Seaborn regression plot (alternative visual)
sns.regplot(x='YEAR', y='ANNUAL', data=df)         # Shows regression line + scatter
plt.title('Seaborn Regression Plot')
plt.show()
