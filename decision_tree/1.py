import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

data = {
    'StudyHours': [2, 4, 6, 8],
    'Attendance': [45, 65, 80, 95],
    'Result': ['Fail', 'Pass', 'Pass', 'Pass']
}

df = pd.DataFrame(data)

df['Result'] = df['Result'].map({'Fail': 0, 'Pass': 1})

X = df[['StudyHours', 'Attendance']]
y = df['Result']

model = DecisionTreeClassifier()
model.fit(X, y)

print("Prediction:", model.predict([[5, 85]])[0])

plot_tree(model)
plt.show()