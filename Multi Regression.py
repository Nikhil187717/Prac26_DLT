import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ----------------------------------
# Step 1: Generate Dataset
# ----------------------------------
X, y = make_regression(
    n_samples=200,
    n_features=3,        # Multiple variables
    noise=10,
    random_state=42
)

data = pd.DataFrame(X, columns=["Feature1", "Feature2", "Feature3"])
data["Target"] = y

print("Sample Data:")
print(data.head())

# ----------------------------------
# Step 2: Train-Test Split
# ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ----------------------------------
# Step 3: Train Regression Model
# ----------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------------
# Step 4: Make Predictions
# ----------------------------------
y_pred = model.predict(X_test)

# ----------------------------------
# Step 5: Evaluate Model
# ----------------------------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Mean Squared Error:", mse)
print("R² Score:", r2)

# ----------------------------------
# Step 6: Visualization (Actual vs Predicted)
# ----------------------------------
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Multiple Linear Regression: Actual vs Predicted")
plt.tight_layout()
plt.show()
