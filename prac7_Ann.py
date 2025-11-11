# !pip install tensorflow matplotlib

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split

# ============================================
# A. LOAD DATASET AND DEFINE MODEL
# ============================================

# Load dataset
data = np.loadtxt('https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv', delimiter=',')

X = data[:, :8]  # Features (8 columns)
y = data[:, 8]   # Target (last column)

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define ANN with 2 hidden layers
model = Sequential([
    Dense(16, activation='relu', input_shape=(8,)),  # Hidden layer 1
    Dense(8, activation='relu'),                      # Hidden layer 2
    Dense(1, activation='sigmoid')                    # Output layer
])

model.summary()

# ============================================
# B. COMPILE AND FIT MODEL
# ============================================

# Compile model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Fit model with epochs and batch size
history = model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")

# ============================================
# C. DIFFERENT EPOCHS AND BATCH SIZES
# ============================================

print("\n--- Different Epochs and Batch Sizes ---")

configs = [(50, 16), (100, 32), (150, 64)]  # (epochs, batch_size)

for epochs, batch_size in configs:
    temp_model = Sequential([
        Dense(16, activation='relu', input_shape=(8,)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    temp_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    temp_model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    _, accuracy = temp_model.evaluate(X_test, y_test, verbose=0)
    print(f"Epochs={epochs}, Batch={batch_size}: Accuracy={accuracy:.4f}")

# ============================================
# D. DIFFERENT ACTIVATION FUNCTIONS
# ============================================

print("\n--- Different Activation Functions ---")

activations = ['relu', 'tanh', 'sigmoid']

for activation in activations:
    act_model = Sequential([
        Dense(16, activation=activation, input_shape=(8,)),
        Dense(8, activation=activation),
        Dense(1, activation='sigmoid')
    ])
    act_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    act_model.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)
    _, accuracy = act_model.evaluate(X_test, y_test, verbose=0)
    print(f"Activation={activation}: Accuracy={accuracy:.4f}")

# ============================================
# VISUALIZE MODEL
# ============================================

from tensorflow.keras.utils import plot_model

# Save model architecture diagram
plot_model(model, to_file='model.png', show_shapes=True)
print("\nModel visualization saved as 'model.png'")
