import numpy as np


class ScratchLogisticRegression:
    def __init__(self, learning_rate = 0.01, iterations = 500, lam = 0.0):
        self.lr = learning_rate
        self.iters = iterations
        self.lam = lam
        self.models = {}
        self.classes = None
    


    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    


    def fit(self, X, y):
        self.classes = np.unique(y)
        n_samples, n_features = X.shape
        

        for c in self.classes:
            y_binary = np.where(y == c, 1, 0)
            weights = np.zeros(n_features)
            bias = 0


            for _ in range(self.iters):
                linear_pred = np.dot(X, weights) + bias
                predictions = self.sigmoid(linear_pred)
                dw = (1 / n_samples) * np.dot(X.T, (predictions - y_binary)) + self.lam * weights
                db = (1 / n_samples) * np.sum(predictions - y_binary)
                weights -= self.lr * dw
                bias -= self.lr * db


            self.models[c] = {"weights": weights, "bias": bias}
    


    def predict_probability(self, X):
        probabilities = {}
        for c, model in self.models.items():
            linear_pred = np.dot(X, model["weights"]) + model["bias"]
            probabilities[c] = self.sigmoid(linear_pred)
        return np.column_stack([probabilities[c] for c in self.classes])
    


    def predict(self, X):
        probs = self.predict_probability(X)
        best_class_indices = np.argmax(probs, axis=1)
        return self.classes[best_class_indices]