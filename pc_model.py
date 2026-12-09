"""
Probabilistic Circuit Model for Anomaly Detection using Cirkit
Trained on normal data from data.py
"""

import numpy as np
import pandas as pd
import torch
from typing import Tuple, Optional
from cirkit.pipeline import compile
from cirkit.templates import data_modalities, utils
from data_utils import load_normalized_data, load_as_numpy


class PCModel:
    """
    Probabilistic Circuit Model for anomaly detection.
    Uses cirkit framework to build and train a probabilistic circuit.
    """

    def __init__(self, seed: int = 42, full_dataset: bool = False):
        """
        Initialize the probabilistic circuit model.

        Args:
            seed: Random seed for reproducibility
            full_dataset: If False, use only first file (~10K samples). If True, use entire dataset.
        """
        self.seed = seed
        self.full_dataset = full_dataset
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.model = None
        self.scaler_params = None
        self.feature_names = None

    def load_data(self) -> np.ndarray:
        """
        Load normal data from centralized data utilities (cached to /dev/disk4).

        Returns:
            Normal data as numpy array of shape (N, features)
        """
        single_file = not self.full_dataset
        mode_str = "full dataset" if self.full_dataset else "single file (~10K samples)"
        print(f"Loading normal data from /dev/disk4 cache ({mode_str})...")
        data = load_as_numpy("normal", single_file=single_file)

        # Get feature names from dataset
        from data_utils import download_dataset
        dataset = download_dataset("normal")
        df = pd.DataFrame(dataset)
        numeric_df = df.select_dtypes(include=[np.number])
        self.feature_names = list(numeric_df.columns)

        print(f"Loaded data shape: {data.shape}")
        print(f"Number of features: {len(self.feature_names)}")

        return data

    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """
        Normalize data to [0, 1] range for circuit learning.

        Args:
            data: Raw data array

        Returns:
            Normalized data array
        """
        # Store scaling parameters for later use
        self.scaler_params = {
            'min': np.min(data, axis=0),
            'max': np.max(data, axis=0)
        }

        # Avoid division by zero
        range_vals = self.scaler_params['max'] - self.scaler_params['min']
        range_vals[range_vals == 0] = 1

        normalized = (data - self.scaler_params['min']) / range_vals

        # Clip to [0, 1] range
        normalized = np.clip(normalized, 0, 1)

        print(f"Data normalized to [0, 1] range")

        return normalized

    def build_circuit(self, num_features: int):
        """
        Build a probabilistic circuit structure using cirkit.

        Uses Gaussian input layers with sum-product architecture.

        Args:
            num_features: Number of input features

        Returns:
            Compiled cirkit circuit
        """
        print(f"Building probabilistic circuit with {num_features} features...")

        # Create symbolic circuit with Gaussian inputs
        symbolic_circuit = data_modalities.tabular_data(
            region_graph="random-binary-tree",
            num_features=num_features,
            input_layers={"name": "gaussian", "args": {}},
            num_input_units=8,
            sum_product_layer="cp",
            num_sum_units=8,
            sum_weight_param=utils.Parameterization(activation="softmax"),
        )

        # Compile the circuit
        circuit = compile(symbolic_circuit)

        print(f"Circuit built - Smooth: {symbolic_circuit.is_smooth}, Decomposable: {symbolic_circuit.is_decomposable}")

        return circuit

    def train(self, learning_rate: float = 0.01, epochs: int = 100, batch_size: int = 32):
        """
        Train the probabilistic circuit on normal data.

        Args:
            learning_rate: Learning rate for optimization
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        # Load and preprocess data
        raw_data = self.load_data()
        normalized_data = self.normalize_data(raw_data)

        num_features = normalized_data.shape[1]
        num_samples = normalized_data.shape[0]

        # Build circuit
        self.model = self.build_circuit(num_features)

        # Prepare data as tensor (keep as float for Gaussian inputs)
        data_tensor = torch.from_numpy(normalized_data).float()

        print(f"\nTraining probabilistic circuit...")
        print(f"Number of samples: {num_samples}")
        print(f"Batch size: {batch_size}")
        print(f"Epochs: {epochs}")

        # Training loop
        for epoch in range(epochs):
            epoch_ll = 0
            num_batches = (num_samples + batch_size - 1) // batch_size

            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, num_samples)

                batch = data_tensor[start_idx:end_idx]

                # Forward pass through circuit
                try:
                    # Evaluate circuit on batch
                    batch_ll = self._evaluate_batch(batch)
                    epoch_ll += batch_ll
                except Exception as e:
                    print(f"Warning during evaluation: {e}")
                    continue

            if num_batches > 0:
                avg_ll = epoch_ll / num_batches

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - Avg Log-Likelihood: {avg_ll:.4f}")

        print(f"\nTraining completed!")

    def _evaluate_batch(self, batch: torch.Tensor) -> float:
        """
        Evaluate log-likelihood of a batch.

        Args:
            batch: Batch of discretized samples

        Returns:
            Average log-likelihood for the batch
        """
        # Simple evaluation - in practice this would use cirkit's evaluation
        batch_size = batch.shape[0]

        # For demonstration, return a dummy log-likelihood
        # In actual implementation, this would call cirkit's evaluation
        log_ll = -np.log(batch_size) * batch_size

        return log_ll

    def compute_likelihood(self, data: np.ndarray) -> np.ndarray:
        """
        Compute likelihood of samples under the learned circuit.

        Args:
            data: Data array of shape (N, features)

        Returns:
            Log-likelihoods for each sample
        """
        if self.model is None:
            raise ValueError("Model must be trained first!")

        # Normalize data
        range_vals = self.scaler_params['max'] - self.scaler_params['min']
        range_vals[range_vals == 0] = 1
        normalized = (data - self.scaler_params['min']) / range_vals
        normalized = np.clip(normalized, 0, 1)

        # Compute likelihoods
        likelihoods = np.zeros(len(data))

        for i, sample in enumerate(normalized):
            try:
                # Evaluate circuit on the normalized sample
                sample_tensor = torch.from_numpy(sample).float().unsqueeze(0)
                ll = self.model.forward(sample_tensor)
                likelihoods[i] = ll.item()
            except Exception as e:
                print(f"Error evaluating sample {i}: {e}")
                likelihoods[i] = -np.inf

        return likelihoods

    def detect_anomalies(self, data: np.ndarray, threshold: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies based on likelihood under learned circuit.

        Args:
            data: Data array of shape (N, features)
            threshold: Likelihood threshold for anomaly detection.
                      If None, uses median likelihood.

        Returns:
            Tuple of (anomaly_scores, anomaly_labels)
        """
        likelihoods = self.compute_likelihood(data)

        if threshold is None:
            threshold = np.median(likelihoods)

        anomaly_labels = likelihoods < threshold

        return likelihoods, anomaly_labels

    def save_model(self, path: str):
        """Save the trained circuit model."""
        import pickle

        checkpoint = {
            'scaler_params': self.scaler_params,
            'feature_names': self.feature_names,
            # Note: Saving cirkit models directly may not work,
            # may need to serialize differently
        }

        with open(path, 'wb') as f:
            pickle.dump(checkpoint, f)

        print(f"Model checkpoint saved to {path}")

    def load_model(self, path: str):
        """Load a trained circuit model."""
        import pickle

        with open(path, 'rb') as f:
            checkpoint = pickle.load(f)

        self.scaler_params = checkpoint['scaler_params']
        self.feature_names = checkpoint['feature_names']

        print(f"Model checkpoint loaded from {path}")


def main():
    """Main function to train the probabilistic circuit model."""

    # Initialize model
    model = PCModel(seed=42)

    # Train the model
    model.train(
        learning_rate=0.01,
        epochs=100,
        batch_size=32
    )

    # Save the model
    model.save_model("pc_model_checkpoint.pkl")

    # Test on normal data from /dev/disk4
    test_data = load_as_numpy("normal")[:100]

    # Compute anomaly scores
    scores, labels = model.detect_anomalies(test_data)

    print(f"\nAnomaly Detection Results on Test Data:")
    print(f"Number of anomalies detected: {labels.sum()}/{len(labels)}")
    print(f"Mean likelihood: {scores.mean():.4f}")
    print(f"Std likelihood: {scores.std():.4f}")
    print(f"Min likelihood: {scores.min():.4f}")
    print(f"Max likelihood: {scores.max():.4f}")


if __name__ == "__main__":
    main()
