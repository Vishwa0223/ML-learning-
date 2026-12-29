import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'Amount': [100, 500, 1000, 200, 5000, 300, 8000, 150],
    'Frequency': [1, 2, 5, 1, 10, 2, 12, 1],
    'Location': [0, 0, 1, 0, 1, 0, 1, 0],
    'Time': [10, 12, 23, 9, 2, 14, 1, 11],
    'Fraud': [0, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)
X = df.drop('Fraud', axis=1)
y = df['Fraud']

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

pred = model.predict(X)

print("Accuracy:", accuracy_score(y, pred))
print("Confusion Matrix:\n", confusion_matrix(y, pred))

if model.predict([[6000, 10, 1, 2]])[0] == 1:
    print("Fraudulent")
else:
    print("Genuine")