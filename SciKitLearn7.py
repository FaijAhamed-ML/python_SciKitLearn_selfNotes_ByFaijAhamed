from sklearn import datasets, svm # Import datasets and svm module from scikit-learn
from sklearn.model_selection import train_test_split # Import train_test_split function
from sklearn.metrics import confusion_matrix, accuracy_score # Import metrics functions

# Load the iris dataset
iris = datasets.load_iris() 
print("Iris dataset loaded.")
print(iris)
X = iris.data
y = iris.target

# Split the dataset into training and testing sets
svc = svm.SVC(kernel='rbf', gamma='auto').fit(X, y) # rbf means radial basis function (a popular kernel)
print("SVM model trained.")

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1) 
print("Dataset split into training and testing sets.") 
svc = svm.SVC(kernel='rbf', gamma='auto').fit(X_train, y_train) # Train the SVM model
print("SVM model trained on training set.")
y_pred = svc.predict(X_test) # Predict the labels for the test set
print("Predictions made on test set.")

cm= confusion_matrix(y_test, y_pred) # Compute confusion matrix
ac= accuracy_score(y_test, y_pred) # Compute accuracy score
print("Confusion Matrix:\n", cm)
print("Accuracy Score:", ac)

