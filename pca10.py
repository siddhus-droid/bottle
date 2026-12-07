
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("parkinsons.data")

# Select input features
X = data.drop(['name', 'status'], axis=1)

# Normalize data
X_scaled = StandardScaler().fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Display variance
print("Explained Variance:", pca.explained_variance_ratio_)

# Graph
plt.scatter(X_pca[:, 0], X_pca[:, 1],
            c=data['status'], cmap='viridis')

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Parkinson's Dataset")
plt.colorbar(label="Status (0 = Healthy, 1 = Parkinson's)")
plt.grid()
plt.show()
