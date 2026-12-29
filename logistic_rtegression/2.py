import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
X = [[1,40],[2,50],[3,55],[4,65]]
y = [0,0,0,1]
model = LogisticRegression()
model.fit(X,y)
new = [[3,60]]
print("Result:", model.predict(new))
print("Probability:", model.predict_proba(new))
p = model.predict(X)
print("Accuracy:", accuracy_score(y,p))
print("Precision:", precision_score(y,p))
print("Recall:", recall_score(y,p))
print("Confusion Matrix:\n", confusion_matrix(y,p))