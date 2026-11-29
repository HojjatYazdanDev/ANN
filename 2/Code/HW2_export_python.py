# %% [markdown]
# 
# <center> <b><h2> Recognition M,N,O from Letter Recognition Dataset <h2></b></center> 
# <center> <b><h3> Second Way : MLP  <h3></b></center> 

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

# %% [markdown]
# ## pre-process data

# %%
# Create a DataFrame (name : data)for easier manipulation
data = pd.DataFrame(features_dataset)
data['label'] = target_dataset

# Filter the DataFrame for only the letters 'M', 'N', 'O' and drop NaN values
filtered_data = data[data['label'].isin(['M', 'N', 'O'])].dropna()

# Split filtered data back into features and labels
filtered_features = filtered_data.drop(columns='label').reset_index(drop=True)
filtered_labels = filtered_data['label'].reset_index(drop=True)

# Define a mapping for one-hot encoding
one_hot_map = {
    'M': [1, 0, 0],
    'N': [0, 1, 0],
    'O': [0, 0, 1]
}

# Apply the mapping to each label using list comprehension
one_hot_labels = np.array([one_hot_map[label] for label in filtered_labels])

# Convert one-hot labels to DataFrame
one_hot_labels_df = pd.DataFrame(one_hot_labels, columns=['M', 'N', 'O'])

# Display the filtered data and labels
print("Filtered data (only letters M, N, O):\n", filtered_features.head(5))
print("\nOne-hot encoded labels:\n", one_hot_labels_df.head(5))

# munber of data of new dataset
num_rows, num_columns = filtered_data.shape
print(f'Number of rows: {num_rows}')
print(f'Number of columns: {num_columns}')


# %% [markdown]
# ## Syngle Layer Perceptron

# %%
from sklearn.model_selection import train_test_split

# Convert filtered features to a NumPy array
X = filtered_features.to_numpy()
y = one_hot_labels  # Use one-hot encoded labels for training

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Activation function (step function)
def step_function(x):
    return 1 if x >= 0 else 0

# Perceptron class
class Perceptron:
    def __init__(self, input_size, num_classes, learning_rate=0.05):
        self.learning_rate = learning_rate
        self.weights = np.random.rand(num_classes, input_size)  # Random weights for each class
        self.biases = np.random.rand(num_classes)  # Random biases for each class

    # Predict function
    def predict(self, inputs):
        totals = np.dot(self.weights, inputs) + self.biases  # Matrix dot product
        return np.array([step_function(total) for total in totals])  # Apply step function for each class

    # Train function
    def train(self, training_inputs, labels, epochs):
        error_list = []  # List to store error for each epoch
        for _ in range(epochs):
            total_error = 0
            for inputs, label in zip(training_inputs, labels):
                predictions = self.predict(inputs)
                # Calculate error for each class
                errors = label - predictions
                total_error += np.sum(np.abs(errors))  # Accumulate total error
                # Update weights and biases
                for i in range(len(errors)):
                    self.weights[i] += self.learning_rate * errors[i] * inputs
                    self.biases[i] += self.learning_rate * errors[i]
            # Store average error for this epoch
            error_list.append(total_error / len(labels))
        return error_list

# Create and train the perceptron
input_size = X_train.shape[1]  # Number of features
num_classes = y_train.shape[1]  # Number of classes (M, N, O)
perceptron = Perceptron(input_size=input_size, num_classes=num_classes)

# Train the perceptron with the features and labels
epochs = 20
all_errors = perceptron.train(X_train, y_train, epochs)

# Calculate training and test accuracy
def calculate_accuracy(inputs, labels):
    correct_predictions = 0
    for input_data, label in zip(inputs, labels):
        predictions = perceptron.predict(input_data)
        correct_predictions += np.sum(predictions == label)  # Count correct predictions
    return (correct_predictions / (len(labels) * labels.shape[1])) * 100  # Average over all classes

# Calculate accuracies for training and test datasets
train_accuracy = calculate_accuracy(X_train, y_train)
test_accuracy = calculate_accuracy(X_test, y_test)

# Print training and test accuracies
print(f'Accuracy on training data: {train_accuracy:.2f}%')
print(f'Accuracy on test data: {test_accuracy:.2f}%')

# Plotting the error curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, epochs + 1), all_errors, label='Average Error')
plt.title('Learning Rate Curve')
plt.xlabel('Epochs')
plt.ylabel('Average Error')
plt.legend()
plt.grid()
plt.show()

# %% [markdown]
# ## Multy Layer Perceptron

# %%
# Import mlp necessary libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# Convert filtered features to a NumPy array
X = filtered_features.to_numpy()
y = one_hot_labels  # Use one-hot encoded labels for training

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create and train the MLP model
mlp = MLPClassifier(hidden_layer_sizes=(100,30), max_iter=600, alpha=1e-4, 
                    solver='sgd', verbose=10, random_state=42)
mlp.fit(X_train, y_train)

# Evaluate the model by train sets
accuracy = mlp.score(X_train, y_train)
print(f"Model accuracy: {accuracy * 100:.2f}%")

# Evaluate the model by test sets
accuracy = mlp.score(X_test, y_test)
print(f"Model accuracy: {accuracy * 100:.2f}%")


