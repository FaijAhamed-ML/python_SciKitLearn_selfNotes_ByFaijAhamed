from sklearn import datasets # Import datasets module from scikit-learn
from sklearn.ensemble import RandomForestClassifier # Import RandomForestClassifier model

iris =datasets.load_iris() 

feature = iris.data
target = iris.target

#create random forest classifier model
RandomForest = RandomForestClassifier(random_state=0, n_jobs=-1)

#train the model
model = RandomForest.fit(feature, target)

# max_features='auto' is deprecated and will be removed in future versions. Use 'sqrt' instead.(sampling sqrt(n_features) at each split)
# bootstrap=True is default value. (sampling with replacement)
# n_estimators=100 is default value. (number of trees in the forest)
# ccp_alpha=0.0 is default value. (complexity parameter used for Minimal Cost-Complexity Pruning)
# class_weight=None is default value. (all classes have weight one)
# criterion='gini' is default value. (function to measure the quality of a split)
# max_depth=None is default value. (nodes are expanded until all leaves are pure or until all leaves contain less than min_samples_split samples)
# max_leaf_nodes=None is default value. (unlimited number of leaf nodes)   
# max_samples=None is default value. (draw n_samples samples to train each base estimator)
# min_impurity_decrease=0.0 is default value. (a node will be split if this split induces a decrease of the impurity greater than or equal to this value)
# min_impurity_split=None is default value. (threshold for early stopping in tree growth)
# min_samples_leaf=1 is default value. (minimum number of samples required to be at a leaf node)
# min_samples_split=2 is default value. (minimum number of samples required to split an internal node)
# min_weight_fraction_leaf=0.0 is default value. (minimum weighted fraction of the sum total of weights (of all the input samples) required to be at a leaf node)
# n_jobs=-1 means using all processors. (number of jobs to run in parallel)
# oob_score=False is default value. (whether to use out-of-bag samples to estimate the generalization accuracy)
# verbose=0 is default value. (no output during fitting)
# warm_start=False is default value. (reuse the solution of the previous call to fit and add more estimators to the ensemble)

RandomForestClassifier(bootstrap=True, ccp_alpha=0.0, class_weight=None,
                       criterion='gini', max_depth=None, max_features='auto',
                       max_leaf_nodes=None, max_samples=None,
                       min_impurity_decrease=0.0, min_impurity_split=None,
                       min_samples_leaf=1, min_samples_split=2,
                       min_weight_fraction_leaf=0.0, n_estimators=100, n_jobs=-1,
                       oob_score=False, random_state=0, verbose=0,
                       warm_start=False)

#Make observations
observations = [[5,4,3,2]]

#Make new observations
observations = [[5,4,3,2]]
#Predict the class for new observations
predicted_class = model.predict(observations)

print("Predicted class for observations", observations, "is:", predicted_class)



