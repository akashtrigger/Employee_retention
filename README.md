<!-- Employee Retention Prediction using Artificial Neural Network (ANN) -->
Project Overview

This project demonstrates how to build an Employee Retention Prediction System using TensorFlow, Keras, and Artificial Neural Networks (ANN).

The model predicts whether an employee is likely to:

Stay in the company
Leave the company

based on employee-related information such as salary, department, satisfaction level, years at company, and work conditions.

Technologies Used
Python
TensorFlow
Keras
Pandas
NumPy
Matplotlib
Scikit-learn
Dataset Information

The dataset contains employee details and retention-related information.

Input Features
Feature	Description
Satisfaction Level	Employee job satisfaction
Last Evaluation	Performance evaluation score
Number of Projects	Total projects handled
Average Monthly Hours	Working hours per month
Time Spent at Company	Years in company
Work Accident	Whether accident occurred
Promotion Last 5 Years	Promotion status
Department	Employee department
Salary	Salary category
Target Variable
Value	Meaning
0	Employee stays
1	Employee leaves
<!-- Project Workflow -->
<!-- 1. Import Libraries -->
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

Libraries are imported for:

Data handling
Neural network modeling
Numerical operations
Visualization
<!-- 2. Load Dataset -->
df = pd.read_csv("employee_retention.csv")

The employee dataset is loaded using Pandas.

<!-- 3. Data Preprocessing -->
Handle Categorical Data
df = pd.get_dummies(df, drop_first=True)

Categorical columns are converted into numerical format.

Separate Features and Labels
X = df.drop("left", axis=1)
y = df["left"]
X contains input features
y contains target labels
Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

Dataset is divided into:

80% Training Data
20% Testing Data
Feature Scaling
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

Scaling improves neural network performance.

<!-- 4. Model Architecture -->
model = keras.Sequential([
    keras.layers.Dense(20, input_dim=X_train.shape[1], activation='relu'),
    keras.layers.Dense(10, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])
Layers Explanation
Layer	Description
Dense(20)	First hidden layer
Dense(10)	Second hidden layer
Dense(1)	Output layer
Sigmoid	Binary classification activation
<!-- 5. Model Compilation -->
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
Compilation Components
Component	Purpose
Adam	Optimizer
Binary Crossentropy	Loss function
Accuracy	Evaluation metric
<!-- 6. Training the Model -->
model.fit(
    X_train,
    y_train,
    epochs=100
)

The ANN model learns employee behavior patterns from the dataset.

<!-- 7. Model Evaluation -->
loss, accuracy = model.evaluate(X_test, y_test)

The trained model is tested on unseen employee data.

<!-- 8. Prediction -->
prediction = model.predict(X_test)

The model predicts whether employees are likely to leave the organization.

Applications
HR analytics
Employee retention analysis
Workforce planning
Company performance improvement
Attrition prediction systems
Advantages of ANN
Learns complex employee behavior patterns
Improves prediction accuracy
Helps reduce employee turnover
Supports better HR decision-making
Conclusion

This project successfully builds an Employee Retention Prediction System using an Artificial Neural Network (ANN).
The model helps organizations predict employee attrition and improve retention strategies using deep learning techniques.