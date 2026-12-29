from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
X=[[600],[800],[1000],[1200]]
Y=[25,32,40,48]
Model=LinearRegression()
Model.fit(X,Y)
prediction=Model.predict([[1600]])
print(prediction)
plt.scatter(X, Y, color="blue", label="Actual Data")
plt.plot(X, Model.predict(X), color="red",label="Regression Line")
plt.scatter(9, prediction, color="green",label="Prediction")
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Linear Regression Graph")
plt.legend()
plt.grid(True)
plt.show()