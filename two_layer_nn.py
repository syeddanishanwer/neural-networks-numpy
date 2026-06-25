import numpy as np
class TwoLayerNeuralNetwork:
    def __init__(self, n_x, n_h, n_y):
        """
        Initializes a True 2-Layer Network.
        n_x -- number of input features (e.g., 3)
        n_h -- number of hidden neurons (e.g., 4)
        n_y -- number of output neurons (e.g., 1)
        """
        # Layer 1 Parameters (Hidden Layer)
        self.W1 = np.random.randn(n_h, n_x) * np.sqrt(2 / n_x) # He Initialization
        self.b1 = np.zeros((n_h, 1))  # Shape: (n_h, 1) Matrix!

        # Layer 2 Parameters (Output Layer)
        self.W2 = np.random.randn(n_y, n_h) * 0.01
        self.b2 = np.zeros((n_y, 1))  # Shape: (n_y, 1) Matrix!

    # ─────────────────────────────────────────────
    # ACTIVATION FUNCTIONS
    # ─────────────────────────────────────────────

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def relu(self, z):
        return np.maximum(0, z)

    # ─────────────────────────────────────────────
    # FORWARD PROPAGATION
    # ─────────────────────────────────────────────

    def forward_propagation(self, X):
        # Layer 1: Linear -> Activation (Using ReLU)
        Z1 = np.dot(self.W1, X) + self.b1
        A1 = self.relu(Z1)

        # Layer 2: Linear -> Activation (Using Sigmoid)
        Z2 = np.dot(self.W2, A1) + self.b2
        A2 = self.sigmoid(Z2)

        # Cache internal matrices to use during backprop
        cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
        return A2, cache

    # ─────────────────────────────────────────────
    # LOSS FUNCTION  ← NEW
    # ─────────────────────────────────────────────

    def compute_loss(self, A2, Y):
        """
        Computes binary cross-entropy loss.
        A2 -- predicted probabilities, shape (n_y, m)
        Y  -- true labels,            shape (n_y, m)
        Returns a scalar loss value.
        """
        m = Y.shape[1]
        # Clip to avoid log(0) numerical errors
        A2_clipped = np.clip(A2, 1e-8, 1 - 1e-8)
        loss = -(1 / m) * np.sum(
            Y * np.log(A2_clipped) + (1 - Y) * np.log(1 - A2_clipped)
        )
        return float(loss)

    # ─────────────────────────────────────────────
    # BACKPROPAGATION
    # ─────────────────────────────────────────────

    def backpropagation(self, cache, X, Y):
        m = X.shape[1]
        A1 = cache["A1"]
        A2 = cache["A2"]
        Z1 = cache["Z1"]

        # LAYER 2 BACKPROPAGATION
        dZ2 = A2 - Y
        dW2 = (1 / m) * np.dot(dZ2, A1.T)

        # Since dZ2 is a 2D matrix, we must specify axis=1 and keepdims=True
        # to ensure db2 stays a clean (1, 1) matrix to match self.b2.
        db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

        # LAYER 1 BACKPROPAGATION
        # Derivative of ReLU activation layer
        dgo1 = (Z1 > 0).astype(float)   # float dtype avoids type-mixing issues
        dZ1 = np.dot(self.W2.T, dZ2) * dgo1
        dW1 = (1 / m) * np.dot(dZ1, X.T)

        # dZ1 has a shape of (n_h, m). We sum horizontally to collapse 'm' columns.
        # keepdims=True locks the output size to a clean (n_h, 1) column vector.
        db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

        grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
        return grads

    # ─────────────────────────────────────────────
    # PARAMETER UPDATE  ← NEW
    # ─────────────────────────────────────────────

    def update_parameters(self, grads, learning_rate=0.01):
        """
        Updates W1, b1, W2, b2 using gradient descent.
        grads         -- dictionary of gradients from backpropagation
        learning_rate -- step size (alpha)
        """
        self.W1 -= learning_rate * grads["dW1"]
        self.b1 -= learning_rate * grads["db1"]
        self.W2 -= learning_rate * grads["dW2"]
        self.b2 -= learning_rate * grads["db2"]

    # ─────────────────────────────────────────────
    # TRAINING LOOP  ← NEW
    # ─────────────────────────────────────────────

    def train(self, X, Y, epochs=1000, learning_rate=0.01, print_every=100):
        """
        Full training loop: forward → loss → backward → update.
        X             -- input data,  shape (n_x, m)
        Y             -- true labels, shape (n_y, m)
        epochs        -- number of iterations over the full dataset
        learning_rate -- gradient descent step size
        print_every   -- print loss every N epochs (0 = silent)
        Returns a list of loss values recorded at each print step.
        """
        loss_history = []

        for i in range(epochs):
            # Forward pass
            A2, cache = self.forward_propagation(X)

            # Compute loss
            loss = self.compute_loss(A2, Y)

            # Backward pass
            grads = self.backpropagation(cache, X, Y)

            # Update parameters
            self.update_parameters(grads, learning_rate)

            # Logging
            if print_every > 0 and i % print_every == 0:
                loss_history.append((i, loss))
                print(f"Epoch {i:>5} | Loss: {loss:.6f}")

        return loss_history

    # ─────────────────────────────────────────────
    # PREDICTION  ← NEW
    # ─────────────────────────────────────────────

    def predict(self, X, threshold=0.5):
        """
        Predicts binary class labels for input X.
        X         -- input data, shape (n_x, m)
        threshold -- decision boundary (default 0.5)
        Returns:
            predictions -- integer array of 0s and 1s, shape (n_y, m)
            probabilities -- raw sigmoid outputs,       shape (n_y, m)
        """
        probabilities, _ = self.forward_propagation(X)
        predictions = (probabilities > threshold).astype(int)
        return predictions, probabilities


# ─────────────────────────────────────────────────
# QUICK DEMO  (remove or ignore in production)
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)

    # Dummy dataset: 3 features, 100 samples, binary labels
    X_demo = np.random.randn(3, 100)
    Y_demo = (np.random.rand(1, 100) > 0.5).astype(int)

    # Build and train
    nn = TwoLayerNeuralNetwork(n_x=3, n_h=4, n_y=1)
    history = nn.train(X_demo, Y_demo, epochs=1000, learning_rate=0.1, print_every=200)

    # Predict
    preds, probs = nn.predict(X_demo)
    accuracy = np.mean(preds == Y_demo) * 100
    print(f"\nTraining Accuracy: {accuracy:.1f}%")
