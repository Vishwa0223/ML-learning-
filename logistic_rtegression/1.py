from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
X = [[1,1], [1,0], [0,0], [0,1]]
y = [1,1,0,0]
model = LogisticRegression()
model.fit(X, y)
predection = model.predict(X)
print("Prediction:", predection)
print("Accuracy:", accuracy_score(y, predection) * 100)
print("Confusion Matrix:")
print(confusion_matrix(y, predection))