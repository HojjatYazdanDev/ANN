# %% [markdown]
# 
# <center> <b><h2>Recognition M,N,O from Letter Recognition Dataset<h2></b></center> 

# %% [markdown]
# ## add common libraries

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %% [markdown]
# ## Import the datasets

# %%
# reading the database
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
letter_recognition = fetch_ucirepo(id=59) 
  
# data (as pandas dataframes) 
features_dataset = letter_recognition.data.features 
target_dataset = letter_recognition.data.targets 

# metadata 
print(letter_recognition.metadata) 
  
# variable information 
print(letter_recognition.variables)

# %%
# printing the top 10 rows of targets
print(target_dataset.head(5))
# printing the top 10 rows of features
print(features_dataset.head(5))

# %% [markdown]
# ## pre-process data

# %%
# mapping function
def letter_to_number(letter):
    if letter == 'M':
        return 0
    elif letter == 'N':
        return 1
    elif letter == 'O':
        return 2
    else:
        return 3

# create a new column as a 'lettr_mapped' column in the 'features dataset' dataframe for train in next part
target_dataset['lettr_mapped'] = target_dataset['lettr'].apply(letter_to_number)

print("\nmapped dataset:")
print(target_dataset[['lettr', 'lettr_mapped']].head(10))

# target_dataset_mapped (easy to use)
target_dataset_mapped = target_dataset['lettr_mapped']

# %% [markdown]
# ## Perceptron Definition and Test

# %%
# Activation function (step function)
def step_function(x):
    return np.where(x >= 0, 1, 0)

# Define Perceptron class
class Perceptron:
    def __init__(self, input_size, num_classes=4, learning_rate=0.05):
        self.learning_rate = learning_rate
        self.weights = np.random.randn(input_size, num_classes) # Weights initialized randomly
        self.bias = np.random.randn(num_classes)  # Bias initialized randomly

    # Predict function
    def predict(self, inputs):
        z = np.dot(inputs, self.weights) + self.bias
        return step_function(z)
    
    def predict_argmax(self, inputs):
        z = np.dot(inputs, self.weights) + self.bias
        return np.argmax(z)  # Use argmax for multi-class classification
    
    # Train function
    def train(self, training_inputs, labels, epochs):
        for _ in range(epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                error = np.zeros(4)
                error[label] = 1  # Error set for the correct label
                # print(error)
                delta = error - prediction
                # Update weights and bias
                self.weights += self.learning_rate * np.outer(inputs, delta)
                self.bias += self.learning_rate * delta

# Use the first 16000 data points for training
x_train = features_dataset.head(16000).to_numpy()  # Training features
y_train = target_dataset_mapped.head(16000).to_numpy()  # Training labels

# Initialize and train the perceptron
input_size = x_train.shape[1]  # Number of features
perceptron = Perceptron(input_size)
perceptron.train(x_train, y_train, epochs=15)

# Calculate training accuracy (on the same data used for training)
print("\nEvaluating model on training data:")
correct_predictions_train = 0  # Count of correct predictions for training data
total_predictions_train = len(y_train)  # Total number of training data points

for inputs, label in zip(x_train, y_train):
    prediction = perceptron.predict_argmax(inputs)
    if prediction == label:
        correct_predictions_train += 1

# Calculate training accuracy
training_accuracy = (correct_predictions_train / total_predictions_train) * 100
print(f"Training Accuracy: {training_accuracy:.2f}%")  # Print training accuracy

# Use the last 4000 data points for testing
x_test = features_dataset.tail(4000).to_numpy()  # Testing features
y_test = target_dataset_mapped.tail(4000).to_numpy()  # Testing labels

# Test the perceptron on test data
print("\nPredictions on test data:")
correct_predictions_test = 0  # Count of correct predictions for test data
total_predictions_test = len(y_test)  # Total number of test data points

for inputs, label in zip(x_test, y_test):
    prediction = perceptron.predict_argmax(inputs)
    if prediction == label:
        correct_predictions_test += 1

# Calculate test accuracy
test_accuracy = (correct_predictions_test / total_predictions_test) * 100
print(f"Test Accuracy: {test_accuracy:.2f}%")  # Print test accuracy


