# -*- coding: utf-8 -*-
"""
Created on Tue Nov 19 14:45:53 2024

@author: andyy
"""

#Import libraries
import sklearn
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#Import libraries from scikit learn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import RandomOverSampler
from collections import Counter

#Check libraries imported correctly
print('sklearn: %s' % sklearn.__version__)
print('numpy: %s' % np.__version__)
print('pandas: %s' % pd.__version__)
print('seaborn: %s' % sns.__version__)

#import data with pandas
col_names = ['ts', 'device', 'co', 'humidity', 'light','gas','motion','smoke','temp']
dataset = pd.read_csv('./data.csv', names=col_names, header=0)

#Way to sample the data set to test more efficiently 
sampled_dataset = dataset.sample(frac=1)    
sampled_dataset_graph = sampled_dataset.sort_values(by='motion', ascending=True)

#Data information summary
dataset.info()

#Ensuring that all the motion is true results are included in the sampled dataset, as there is a small amount of them
motion_true_dataset = dataset[dataset['motion'] == 1]
sampled_dataset = pd.concat([sampled_dataset, motion_true_dataset]).drop_duplicates()

#Ensuring correct colour coding on the pairplot
custom_palette = {False: 'blue', True: 'orange'}

# Plot the pairwise bivariate distributions with the 'motion' column as the hue
graph = sns.pairplot(sampled_dataset_graph, hue='motion', palette=custom_palette, plot_kws={'alpha': 0.8})

#Access the existing legend handles and swap labels
handles = graph._legend_data.values()  # Get the handles (color markers)
labels = ['False', 'True']  # Corrected order of labels

# Remove the existing legend
graph._legend.remove()

# Add the new legend with corrected labels
plt.legend(handles, labels, title='motion',bbox_to_anchor=(1.5,3.7))
plt.show()

#visualise class label (to check data balance)
false=dataset[dataset['motion']==0].shape[0]
true=dataset[dataset['motion']==1].shape[0]
label= [false, true]
plt.pie(label, labels = ['false', 'true'], startangle=90, autopct='%1.1f%%')
plt.tight_layout()
plt.show()

#define features and target

#Cleaning data for scaling
# 1. Encode 'device' (categorical/object column) using LabelEncoder
if sampled_dataset['device'].dtype == 'object':
    sampled_dataset['device'] = LabelEncoder().fit_transform(sampled_dataset['device'])

# 2. Convert 'light' (bool column) to integer (0/1)
if sampled_dataset['light'].dtype == 'bool':
    sampled_dataset['light'] = sampled_dataset['light'].astype(int)

# 3. Verify all columns except 'motion' are numeric
# Drop 'motion' column and convert the DataFrame to a numpy array
X = sampled_dataset.drop(columns=['motion']).to_numpy()

# 4. Ensure X is entirely numeric
X = X.astype(float)

#selects all rows and motion column
Y = sampled_dataset.iloc[:, 6].to_numpy()

#Manipulating data to print X in a clear format
np.set_printoptions(threshold=np.inf, linewidth=1000)
col_names_without_motion = [col for col in col_names if col != 'motion']
X_without_motion = dataset[col_names_without_motion].to_numpy() 
dataset_without_motion = pd.DataFrame(X_without_motion, columns=col_names_without_motion)

#Print a maximum of 10 rows, with each row formatted with slashes between values
print("Features:")
print(dataset_without_motion.head(10)) 
#First 5, then '...', then last 5 values
print('Target:', ' '.join(map(str, np.concatenate([Y[:5], ['...'], Y[-5:]])))) 

#Feature standardisation (centering and scaling)
np.set_printoptions(threshold=100)
sc_X = StandardScaler()
X = sc_X.fit_transform(X)
print('X after scaling')
print(X)

oversampler = RandomOverSampler(random_state=42)
X_resampled, Y_resampled = oversampler.fit_resample(X, Y)

#Split in training and test data
X_train, X_test, y_train, y_test = train_test_split(X_resampled, Y_resampled, test_size=0.5, random_state=42)
print("X_train", X_train.shape)
print("Y_train", y_train.shape)
print("X_test", X_test.shape)
print("X_test", y_test.shape)

print("Class distribution in Y_train:", Counter(y_train))
print("Class distribution in Y_test:", Counter(y_test))


#Build the KNN clasifier
#Initialise model with basic values
knn = KNeighborsClassifier(n_neighbors= 5, metric= 'minkowski', p= 2)
#Fit model on training data
knn.fit(X_train, y_train)

#Model predictions on test data
Y_predict = knn.predict(X_test)
np.set_printoptions(threshold=100)
print(Y_predict)
#Classification accuracry (accuray score) on test data
Accuracy = accuracy_score(Y_predict, y_test)
print('Accuracy Score:', Accuracy)

cm = (confusion_matrix(y_test, Y_predict))

# Plotting the Confusion Matrix
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['False', 'True'], yticklabels=['False', 'True'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()


#Define the hyperparameter distributions for RandomizedSearchCV
optimisation_parameters = {
    'n_neighbors': randint(1, 10),  # Randomly sample n_neighbors between 3 and 50
    'metric': ['minkowski', 'euclidean', 'manhattan'],
    'p': [1, 2],  # p=1 for Manhattan, p=2 for Euclidean
}

#Perform RandomizedSearchCV to find the best hyperparameters using cross-validation
checking_optimisation_parameters = RandomizedSearchCV(knn, optimisation_parameters, n_iter=20, cv=5, scoring='accuracy', n_jobs=-1, random_state=42)

#Fit the randomized search to the training data
checking_optimisation_parameters.fit(X_train, y_train)
best_knn = checking_optimisation_parameters.best_estimator_
Y_predict_optimized = best_knn.predict(X_test)

#Output the best hyperparameters found by RandomizedSearchCV
print("Best Hyperparameters:", checking_optimisation_parameters.best_params_)
print("Best Cross-Validation Accuracy: {:.4f}".format(checking_optimisation_parameters.best_score_))


#Evaluate the best model on the test set
test_accuracy = best_knn.score(X_test, y_test)
print(f"Test Set Accuracy: {test_accuracy:.4f}")
optimized_accuracy = accuracy_score(y_test, Y_predict_optimized)
print(f"Accuracy with Optimized Parameters: {optimized_accuracy:.4f}")


cm_optimized = confusion_matrix(y_test, Y_predict_optimized)

# Plot the new confusion matrix
plt.figure(figsize=(7, 5))
sns.heatmap(cm_optimized, annot=True, fmt="d", cmap="Blues", xticklabels=['False', 'True'], yticklabels=['False', 'True'])
plt.title('Confusion Matrix with Optimized Parameters')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

#Making prediction for a new datapoint [-0.653979, -2.14239, 3.13087, 2.0414, -0.564321,0.112123,'?',-0.562697,2.82605]
#Create data frame with this data (format the data for pandas)
col = ['ts', 'device', 'co', 'humidity', 'light','gas','motion','smoke','temp']
pd.DataFrame([[-0.653979, -2.14239, 3.13087, 2.0414, -0.564321,0.112123,'?',-0.562697,2.82605]], columns =col)
#Make predictions
new_prediction = knn.predict(sc_X.transform(np.array([[-0.653979, -2.14239, 3.13087, 2.0414, -0.564321,0.112123,-0.562697,2.82605]])))
print('Predicted value on new data', new_prediction)













