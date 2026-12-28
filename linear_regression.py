import numpy as np
from sklearn.linear_model import LinearRegression

# Input data
X = [[1], [2], [3], [4], [5]]

# Output data
y = [20, 30, 40, 50, 60]

# Create model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Find slope and intercept
m = model.coef_[0]
c = model.intercept_

print("Slope:", m)
print("Intercept:", c)

# Predict result for 6 hours
prediction = model.predict([[6]])
print("Predicted Hours:", prediction[0])
