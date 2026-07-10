"""
ML Lab Exercise: Simple Linear Regression
Dataset: Years of Experience vs Salary (two columns only)
Independent variable (X): YearsExperience
Dependent variable (y): Salary
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------------------------
# Step 1: Load / Create Dataset (two columns only)
# -------------------------------------------------
np.random.seed(42)
years_experience = np.round(np.sort(np.random.uniform(1, 10, 30)), 1)
salary = 25000 + 9000 * years_experience + np.random.normal(0, 4000, 30)

df = pd.DataFrame({
    "YearsExperience": years_experience,
    "Salary": np.round(salary, 2)
})

# Save dataset to CSV (so it looks like a downloaded dataset)
df.to_csv("/home/claude/salary_data.csv", index=False)
print("Dataset preview:\n", df.head(), "\n")

# -------------------------------------------------
# Step 2: Split data into X (independent) and y (dependent)
# -------------------------------------------------
X = df[["YearsExperience"]]   # independent variable
y = df["Salary"]              # dependent variable

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------
# Step 3: Implement Simple Linear Regression
# -------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# -------------------------------------------------
# Step 4: Slope and Intercept
# -------------------------------------------------
slope = model.coef_[0]
intercept = model.intercept_

print(f"Slope (m): {slope:.4f}")
print(f"Intercept (c): {intercept:.4f}\n")

# -------------------------------------------------
# Step 5: Performance Metrics
# -------------------------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Performance Metrics on Test Data:")
print(f"Mean Absolute Error (MAE):  {mae:.4f}")
print(f"Mean Squared Error (MSE):   {mse:.4f}")
print(f"Root Mean Squared Error:    {rmse:.4f}")
print(f"R-squared (R2 Score):       {r2:.4f}\n")

# -------------------------------------------------
# Step 6: Best Fit Line Equation
# -------------------------------------------------
print(f"Best Fit Line Equation: Salary = {slope:.2f} * YearsExperience + {intercept:.2f}\n")

# -------------------------------------------------
# Step 7: Visualization
# -------------------------------------------------
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, model.predict(X), color="red", linewidth=2, label="Best Fit Line")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Simple Linear Regression: Salary vs Experience")
plt.legend()
plt.tight_layout()
plt.savefig("/home/claude/regression_plot.png", dpi=150)
print("Plot saved as regression_plot.png")