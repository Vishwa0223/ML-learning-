from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
X = [[1], [2], [3], [4], [5]]
Y = [35, 40, 50, 55, 65]
Model = LinearRegression()
Model.fit(X, Y)
prediction = Model.predict([[9]])
print(prediction)
plt.scatter(X, Y, color="blue", label="Actual Data")
plt.plot(X, Model.predict(X), color="red",label="Regression Line")
plt.scatter(9, prediction, color="green",label="Prediction")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Linear Regression Graph")
plt.legend()
plt.grid(True)
plt.show()