
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

# Load dataset
data = pd.read_excel("climate_svm_binary_dataset.xlsx")

# Input and output
X = data[['Temperature_C', 'Humidity_Percent']]
y = data['Climate_Class']

# Train SVM model
model = SVC(kernel='linear')
model.fit(X, y)

# Accuracy
print("Accuracy:", model.score(X, y) * 100, "%")

# Create decision boundary
a, b = np.meshgrid(
    np.linspace(X.iloc[:, 0].min()-2, X.iloc[:, 0].max()+2, 100),
    np.linspace(X.iloc[:, 1].min()-2, X.iloc[:, 1].max()+2, 100)
)

grid = pd.DataFrame({
    'Temperature_C': a.ravel(),
    'Humidity_Percent': b.ravel()
})

pred = model.predict(grid)
pred = pd.factorize(pred)[0].reshape(a.shape)

# Plot graph
plt.contour(a, b, pred, levels=[0.5],
            colors='black', linestyles='dashed')

for label, color in zip(model.classes_, ['blue', 'orange']):
    plt.scatter(X[y == label].iloc[:, 0],
                X[y == label].iloc[:, 1],
                color=color, label=label)

plt.xlabel("Temperature (°C)")
plt.ylabel("Humidity (%)")
plt.title("SVM Climate Classification")
plt.legend()
plt.grid()
plt.show()
