
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Load dataset
data = pd.read_csv("salaries.csv")

# Convert text into numbers
X = pd.get_dummies(data[['company', 'job', 'degree']])
y = data['salary_more_then_100k']

# Train model
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X, y)

# Predict new sample
new = pd.DataFrame([{
    'company': 'google',
    'job': 'business manager',
    'degree': 'masters'
}])

new = pd.get_dummies(new).reindex(columns=X.columns, fill_value=0)

prediction = model.predict(new)

print("Predicted Salary:", "Above 100K" if prediction[0] == 1 else "Below 100K")

# Plot Decision Tree
plt.figure(figsize=(14, 7))
plot_tree(model, feature_names=X.columns,
          class_names=['Below 100K', 'Above 100K'],
          filled=True, rounded=True)
plt.title("Decision Tree Classification")
plt.show()
