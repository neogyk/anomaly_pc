"""
Training script for Probabilistic Circuit model on anomaly detection.
Uses data cached to /dev/disk4 via data_utils.
"""

import numpy as np
import pandas as pd
from pc_model import PCModel
from data_utils import load_as_numpy
import argparse


def main():
    parser = argparse.ArgumentParser(description="Train probabilistic circuit model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="pc_model.pkl", help="Output model path")
    parser.add_argument("--full", action="store_true", help="Use full dataset (default: use single file ~10K samples)")

    args = parser.parse_args()

    print("=" * 60)
    print("Probabilistic Circuit Model Training")
    print("=" * 60)

    # Initialize model
    print(f"\nInitializing model with seed={args.seed}...")
    model = PCModel(seed=args.seed, full_dataset=args.full)

    # Train the model
    print(f"\nTraining parameters:")
    print(f"  - Dataset mode: {'Full dataset' if args.full else 'Single file (~10K samples)'}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Learning rate: {args.learning_rate}")

    model.train(
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    # Save the model
    model.save_model(args.output)

    # Evaluate on normal data
    print("\n" + "=" * 60)
    print("Evaluation on Normal Data")
    print("=" * 60)

    # Load from /dev/disk4 cache
    normal_data = load_as_numpy("normal")
    eval_data = normal_data[:500]
    print(f"Evaluating on {len(eval_data)} normal samples...")

    scores, labels = model.detect_anomalies(eval_data)

    print(f"\nResults:")
    print(f"  - Samples evaluated: {len(eval_data)}")
    print(f"  - Anomalies detected: {labels.sum()} ({100*labels.sum()/len(labels):.1f}%)")
    print(f"  - Mean likelihood: {scores.mean():.6f}")
    print(f"  - Std likelihood: {scores.std():.6f}")
    print(f"  - Min likelihood: {scores.min():.6f}")
    print(f"  - Max likelihood: {scores.max():.6f}")

    print("\n" + "=" * 60)
    print(f"Model saved to: {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
