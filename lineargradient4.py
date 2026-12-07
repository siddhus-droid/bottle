
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("agriculture_irrigation_100 (3) (1).csv")

# Input and output
X = data[['Temperature', 'Humidity', 'Rainfall', 'WindSpeed']].values
y = data['SoilMoisture'].values

# Normalize input features
X = (X - X.mean(axis=0)) / X.std(axis=0)

# Add bias column
X = np.c_[np.ones(X.shape[0]), X]

# Initialize parameters
theta = np.zeros(X.shape[1])
alpha = 0.01
iterations = 5000
m = len(y)
cost = []

# Gradient Descent
for i in range(iterations):
    y_pred = X @ theta
    error = y_pred - y

    theta = theta - (alpha / m) * (X.T @ error)

    cost.append(np.mean(error ** 2) / 2)

# Final prediction
y_pred = X @ theta

# Error
rmse = np.sqrt(np.mean((y - y_pred) ** 2))
print("RMSE:", rmse)

# Graph 1: Cost Function
plt.plot(cost)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Gradient Descent")
plt.show()

# Graph 2: Actual vs Predicted
plt.scatter(y, y_pred)
plt.xlabel("Actual Soil Moisture")
plt.ylabel("Predicted Soil Moisture")
plt.title("Actual vs Predicted")
plt.show()
