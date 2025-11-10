from sklearn import datasets # Import datasets module from scikit-learn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis # Import LDA model

# Load the iris dataset
iris = datasets.load_iris()
X = iris.data # Feature matrix
y = iris.target # Target vector

# Create and fit the LDA model
lda = LinearDiscriminantAnalysis(n_components=2) # Initialize LDA with 2

x_lda = lda.fit(X, y).transform(X) # Fit and transform the data

print(x_lda.shape) # Print the shape of the transformed data
print(" ")
print(x_lda[:5]) # Print the first 5 rows of the transformed data
print(" ")
print("the existing features count:", X.shape[1]) # Print the original feature count
print("the reduced features count:", x_lda.shape[1]) # Print the reduced feature count
print(" ")

