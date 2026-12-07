
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("EXPT-5-Satellite_Telemetry_KNN_50_Rows.csv")

# Select two features
X = data[['Temperature_C', 'Battery_Voltage_V']].values
y = data['Satellite_Status'].values

# Normalize data
mean = X.mean(axis=0)
std = X.std(axis=0)
X = (X - mean) / std

# New observation
new = np.array([[50, 10.4]])
new = (new - mean) / std

# KNN algorithm
distance = np.sqrt(np.sum((X - new)**2, axis=1))
k = np.argsort(distance)[:3]

labels, counts = np.unique(y[k], return_counts=True)
prediction = labels[np.argmax(counts)]

print("Predicted Satellite Status:", prediction)

# Plot existing data
colors = {'Critical': 'red', 'Normal': 'green', 'Warning': 'orange'}

for status, color in colors.items():
    points = X[y == status]
    plt.scatter(points[:, 0], points[:, 1],
                color=color, label=status)

# Plot new observation
plt.scatter(new[0, 0], new[0, 1],
            color='blue', marker='*', s=200,
            label='New Point')

plt.xlabel("Temperature (Scaled)")
plt.ylabel("Battery Voltage (Scaled)")
plt.title("KNN: New Observation vs Existing Data")
plt.legend()
plt.grid()
plt.show()
