import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import datasets
from sklearn import metrics

# Load the iris dataset
iris = datasets.load_iris()
feature = iris.data
target = iris.target

print("full feature data:\n", feature)
print("full target data:\n", target)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(feature, target, test_size=0.3, random_state=1)

# Create a RandomForestClassifier model
Classifier = RandomForestClassifier(n_estimators=10)
# Train the model
model = Classifier.fit(X_train, y_train)

# Make predictions on the test set
feature_pred = model.predict(X_test).astype(int)
print("Test set true values:\n", y_test)
print("Predicted values for test set:\n", feature_pred)


# Evaluate the model
accuracy = metrics.accuracy_score(y_test, feature_pred)
print("Accuracy of the model:", accuracy)

from matplotlib import pyplot as plt  #import matplotlib.pyplot as plt
from sklearn import tree # import tree module from sklearn

fig = plt.figure() # create a new figure

# Plot one of the trees from the forest
tree.plot_tree(model.estimators_[5])
fig.savefig("random_forest_tree.png")
plt.show()

# Plot another tree from the forest
tree.plot_tree(model.estimators_[8])
fig.savefig("random_forest_tree2.png")
plt.show()