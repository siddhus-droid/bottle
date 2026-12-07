
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("Country_data(1).csv")

# Select numerical data
X = data.drop('country', axis=1)

# Normalize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means
model = KMeans(n_clusters=3, random_state=42, n_init=10)
data['Cluster'] = model.fit_predict(X_scaled)

# Display clusters
print(data[['country', 'Cluster']])

# Plot graph
plt.scatter(data['gdpp'], data['income'],
            c=data['Cluster'], cmap='viridis')

plt.xlabel("GDP per Capita")
plt.ylabel("Income")
plt.title("K-Means Country Clustering")
plt.colorbar(label="Cluster")
plt.show()
