import pandas as pd
from sklearn import datasets

iris =datasets.load_iris()
X= iris.data
y= iris.feature_names

pd_Frame = pd.DataFrame(X, columns=y) # create DataFrame from data
target = iris.target


print(pd_Frame)


