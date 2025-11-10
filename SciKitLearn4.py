from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier

iris =datasets.load_iris()

feature = iris.data
target = iris.target



x_train , x_test , y_train , y_test = train_test_split (feature,target,train_size=0.9, test_size =0.1 , random_state =42)

print("x_train:", x_train)
print("y_train:", y_train)
print("x_test:", x_test)
print("y_test:", y_test)
print(" ")

