import numpy as np
import random
import math
from collections import Counter

class CustomLabelEncoder:
    def __init__(self):
        self.classes_ = []
        self.class_to_index = {}

    def fit_transform(self, data):
        unique_values = list(set(data))
        self.classes_ = sorted(unique_values)
        self.class_to_index = {cls: idx for idx, cls in enumerate(self.classes_)}
        return np.array([self.class_to_index[val] for val in data])

    def transform(self, data):
        return np.array([self.class_to_index.get(val, -1) for val in data])

class CustomStandardScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit_transform(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_ = np.where(self.scale_ == 0, 1, self.scale_)
        return (X - self.mean_) / self.scale_

    def transform(self, X):
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler must be fitted before transform")
        return (X - self.mean_) / self.scale_

def compute_class_weight_balanced(classes, y):
    unique_classes = np.unique(y)
    class_counts = np.array([np.sum(y == cls) for cls in unique_classes])
    total_samples = len(y)
    weights = total_samples / (len(unique_classes) * class_counts)
    
    if len(unique_classes) == 2:
        minority_class = unique_classes[np.argmin(class_counts)]
        majority_class = unique_classes[np.argmax(class_counts)]
        weights[unique_classes == minority_class] *= 2.0
        weights[unique_classes == majority_class] *= 0.9
    
    return {cls: weight for cls, weight in zip(unique_classes, weights)}

def oversample_minority_class(X, y, target_ratio=0.3):
    unique_classes = np.unique(y)
    if len(unique_classes) != 2:
        return X, y
    
    class_counts = np.array([np.sum(y == cls) for cls in unique_classes])
    minority_class = unique_classes[np.argmin(class_counts)]
    majority_class = unique_classes[np.argmax(class_counts)]
    
    minority_indices = np.where(y == minority_class)[0]
    majority_indices = np.where(y == majority_class)[0]
    
    current_ratio = len(minority_indices) / len(y)
    if current_ratio >= target_ratio:
        return X, y
    
    target_minority_count = int(target_ratio * len(majority_indices) / (1 - target_ratio))
    additional_samples = target_minority_count - len(minority_indices)
    
    if additional_samples <= 0:
        return X, y
    
    oversample_indices = np.random.choice(minority_indices, size=additional_samples, replace=True)
    
    X_oversampled = np.vstack([X, X[oversample_indices]])
    y_oversampled = np.concatenate([y, y[oversample_indices]])
    
    shuffle_indices = np.random.permutation(len(X_oversampled))
    X_oversampled = X_oversampled[shuffle_indices]
    y_oversampled = y_oversampled[shuffle_indices]
    
    return X_oversampled, y_oversampled

def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
    focal_weight = alpha * (1 - pt) ** gamma
    
    bce_loss = - (y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    return np.mean(focal_weight * bce_loss)

class HardCodedNeuralNetwork:
    def __init__(self, input_size, hidden_sizes=[32, 16], output_size=1, learning_rate=0.001, use_focal_loss=False):
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.use_focal_loss = use_focal_loss
        
        self.layers = []
        layer_sizes = [input_size] + hidden_sizes + [output_size]

        for i in range(len(layer_sizes) - 1):
            layer = {
                'W': np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.01,
                'b': np.zeros((1, layer_sizes[i+1])),
                'mW': np.zeros((layer_sizes[i], layer_sizes[i+1])),
                'vW': np.zeros((layer_sizes[i], layer_sizes[i+1])),
                'mb': np.zeros((1, layer_sizes[i+1])),
                'vb': np.zeros((1, layer_sizes[i+1]))
            }
            self.layers.append(layer)

        self.t = 0

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return np.where(x > 0, 1, 0)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def sigmoid_derivative(self, x):
        s = self.sigmoid(x)
        return s * (1 - s)

    def forward(self, X):
        self.cache = {'A0': X}

        for i, layer in enumerate(self.layers):
            Z = np.dot(self.cache[f'A{i}'], layer['W']) + layer['b']

            if i < len(self.layers) - 1:
                A = self.relu(Z)
            else:
                A = self.sigmoid(Z)

            self.cache[f'Z{i+1}'] = Z
            self.cache[f'A{i+1}'] = A

        return self.cache[f'A{len(self.layers)}']

    def backward(self, y, sample_weights=None, beta1=0.9, beta2=0.999, epsilon=1e-8):
        m = y.shape[0]
        
        if sample_weights is None:
            sample_weights = np.ones((m, 1))
        else:
            sample_weights = sample_weights.reshape(-1, 1)
        
        output_idx = len(self.layers)
        y_pred = self.cache[f'A{output_idx}']
        y_true = y.reshape(-1, 1)
        
        if self.use_focal_loss:
            pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
            focal_weight = 0.25 * (1 - pt) ** 2.0
            
            d_pred = y_pred - y_true
            d_focal = focal_weight * d_pred
            
            dA = d_focal * sample_weights
        else:
            dA = (y_pred - y_true) * sample_weights
        
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            
            A_prev = self.cache[f'A{i}']
            Z_curr = self.cache[f'Z{i+1}']
            
            if i == len(self.layers) - 1:
                dZ = dA
            else:
                dZ = dA * self.relu_derivative(Z_curr)
            
            dW = np.dot(A_prev.T, dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m
            
            self.t += 1
            
            layer['mW'] = beta1 * layer['mW'] + (1 - beta1) * dW
            layer['vW'] = beta2 * layer['vW'] + (1 - beta2) * (dW ** 2)
            mW_hat = layer['mW'] / (1 - beta1 ** self.t)
            vW_hat = layer['vW'] / (1 - beta2 ** self.t)
            layer['W'] -= self.learning_rate * mW_hat / (np.sqrt(vW_hat) + epsilon)
            
            layer['mb'] = beta1 * layer['mb'] + (1 - beta1) * db
            layer['vb'] = beta2 * layer['vb'] + (1 - beta2) * (db ** 2)
            mb_hat = layer['mb'] / (1 - beta1 ** self.t)
            vb_hat = layer['vb'] / (1 - beta2 ** self.t)
            layer['b'] -= self.learning_rate * mb_hat / (np.sqrt(vb_hat) + epsilon)
            
            if i > 0:
                dA = np.dot(dZ, layer['W'].T)

    def train(self, X, y, epochs=10, batch_size=32, class_weights=None, handle_imbalance=True, oversample_ratio=0.3, verbose=True):
        
        if handle_imbalance:
            print("Applying class imbalance handling techniques...")
            
            if class_weights is None:
                class_weights = compute_class_weight_balanced(np.unique(y), y)
            
            X, y = oversample_minority_class(X, y, target_ratio=oversample_ratio)
            
            print(f"After oversampling: {len(X)} samples")
            print(f"Class distribution: {np.bincount(y)}")
        
        if class_weights is None:
            class_weights = {cls: 1.0 for cls in np.unique(y)}
        
        sample_weights = np.array([class_weights[label] for label in y])
        
        for epoch in range(epochs):
            indices = np.random.permutation(len(X))
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            weights_shuffled = sample_weights[indices]

            epoch_loss = 0
            num_batches = 0

            for i in range(0, len(X_shuffled), batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                weights_batch = weights_shuffled[i:i+batch_size]

                y_pred = self.forward(X_batch)

                if self.use_focal_loss:
                    loss = focal_loss(y_batch, y_pred.flatten())
                else:
                    loss = self.binary_crossentropy_loss(y_batch, y_pred.flatten())
                
                weighted_loss = np.mean(loss * weights_batch)
                epoch_loss += weighted_loss
                num_batches += 1

                self.backward(y_batch, weights_batch)

            if verbose:
                avg_loss = epoch_loss / num_batches
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    def predict(self, X):
        return self.forward(X)

    def binary_crossentropy_loss(self, y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        y_true = y_true.reshape(-1)
        y_pred = y_pred.reshape(-1)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def evaluate(self, X, y):
        y_pred_probs = self.predict(X)
        y_pred = (y_pred_probs.flatten() > 0.5).astype(int)

        accuracy = np.mean(y_pred == y)

        results = {'accuracy': accuracy}

        for cls in np.unique(y):
            mask = y == cls
            if np.sum(mask) > 0:
                class_acc = np.mean(y_pred[mask] == y[mask])
                results[f'accuracy_class_{cls}'] = class_acc

        return results

class SimpleTextProcessor:
    def __init__(self, vocab_size=5000, max_features=100):
        self.vocab_size = vocab_size
        self.max_features = max_features
        self.word_to_index = {}
        self.index_to_word = {}

    def fit_transform(self, texts):
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)

        word_counts = Counter(all_words)
        most_common = word_counts.most_common(self.vocab_size)

        for idx, (word, _) in enumerate(most_common):
            self.word_to_index[word] = idx
            self.index_to_word[idx] = word

        features = []
        for text in texts:
            words = text.lower().split()
            feature_vector = np.zeros(self.max_features)
            for i, word in enumerate(words[:self.max_features]):
                if word in self.word_to_index:
                    feature_vector[i] = self.word_to_index[word] + 1
            features.append(feature_vector)

        return np.array(features)

    def transform(self, texts):
        features = []
        for text in texts:
            words = text.lower().split()
            feature_vector = np.zeros(self.max_features)
            for i, word in enumerate(words[:self.max_features]):
                if word in self.word_to_index:
                    feature_vector[i] = self.word_to_index[word] + 1
            features.append(feature_vector)

        return np.array(features)

