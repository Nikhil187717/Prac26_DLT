import numpy as np

# -----------------------------
# Step 1: Activation Functions
# -----------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# -----------------------------
# Step 2: Input Dataset
# -----------------------------
# XOR-like problem
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

# -----------------------------
# Step 3: Initialize Weights
# -----------------------------
np.random.seed(42)

input_layer_neurons = 2
hidden_layer_neurons = 3
output_neurons = 1

weights_input_hidden = np.random.uniform(size=(input_layer_neurons, hidden_layer_neurons))
weights_hidden_output = np.random.uniform(size=(hidden_layer_neurons, output_neurons))

learning_rate = 0.5

# -----------------------------
# Step 4: Training (Backpropagation)
# -----------------------------
for epoch in range(5000):

    # ---- Forward Propagation ----
    hidden_input = np.dot(X, weights_input_hidden)
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, weights_hidden_output)
    predicted_output = sigmoid(final_input)

    # ---- Error Calculation ----
    error = y - predicted_output

    # ---- Backpropagation ----
    d_output = error * sigmoid_derivative(predicted_output)
    d_hidden = d_output.dot(weights_hidden_output.T) * sigmoid_derivative(hidden_output)

    # ---- Update Weights ----
    weights_hidden_output += hidden_output.T.dot(d_output) * learning_rate
    weights_input_hidden += X.T.dot(d_hidden) * learning_rate

    # Print error occasionally
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Error: {np.mean(np.abs(error))}")

# -----------------------------
# Step 5: Final Output
# -----------------------------
print("\nFinal Predictions:")
print(predicted_output)
