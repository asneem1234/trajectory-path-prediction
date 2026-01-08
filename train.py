"""
Example training script for trajectory prediction models.

This script demonstrates how to:
1. Generate synthetic trajectory data
2. Train a classical baseline model
3. Train a quantum-enhanced model
4. Compare results
"""

import os
import sys
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data.data_utils import (
    TrajectoryDataGenerator,
    TrajectoryPreprocessor,
    split_train_val_test
)
from classical.trajectory_lstm import create_model
from classical.trainer import Trainer, TrajectoryDataset
from hybrid.quantum_trajectory_model import create_hybrid_model
from utils.visualization import plot_training_history, plot_trajectory


def load_config(config_path: str = "../configs/default_config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    # Load configuration
    config = load_config()
    
    print("=" * 60)
    print("Quantum-Enhanced Trajectory Prediction Training")
    print("=" * 60)
    
    # Set device
    device = config['training']['device'] if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Step 1: Generate data
    print("\n" + "=" * 60)
    print("Step 1: Generating Synthetic Data")
    print("=" * 60)
    
    generator = TrajectoryDataGenerator(dt=0.1)
    trajectories, labels = generator.generate_dataset(
        n_samples=config['data']['n_samples'],
        scenario_distribution=config['data']['scenario_distribution']
    )
    print(f"Generated {len(trajectories)} trajectories")
    print(f"Trajectory shape: {trajectories[0].shape}")
    
    # Step 2: Preprocess data
    print("\n" + "=" * 60)
    print("Step 2: Preprocessing Data")
    print("=" * 60)
    
    preprocessor = TrajectoryPreprocessor(
        sequence_length=config['data']['sequence_length'],
        prediction_horizon=1,  # Single-step prediction
        normalize=config['data']['normalize']
    )
    
    X, y = preprocessor.create_sequences(trajectories)
    print(f"Input shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        X, y,
        train_ratio=config['data']['train_ratio'],
        val_ratio=config['data']['val_ratio'],
        test_ratio=config['data']['test_ratio']
    )
    print(f"Train samples: {len(X_train)}")
    print(f"Val samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create data loaders
    train_dataset = TrajectoryDataset(X_train, y_train)
    val_dataset = TrajectoryDataset(X_val, y_val)
    test_dataset = TrajectoryDataset(X_test, y_test)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False
    )
    
    # Step 3: Train classical baseline
    print("\n" + "=" * 60)
    print("Step 3: Training Classical LSTM Baseline")
    print("=" * 60)
    
    classical_model = create_model(
        model_type="lstm",
        input_size=config['model']['input_size'],
        hidden_size=config['model']['hidden_size'],
        num_layers=config['model']['num_layers'],
        output_size=config['model']['output_size'],
        dropout=config['model']['dropout']
    )
    
    classical_trainer = Trainer(
        model=classical_model,
        device=device,
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    classical_history = classical_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['training']['epochs'],
        early_stopping_patience=config['training']['early_stopping_patience'],
        save_path=os.path.join(config['paths']['model_dir'], 'classical_best.pth')
    )
    
    # Step 4: Train quantum-enhanced model
    print("\n" + "=" * 60)
    print("Step 4: Training Quantum-Enhanced Model")
    print("=" * 60)
    
    quantum_model = create_hybrid_model(
        model_type="quantum_lstm",
        input_size=config['model']['input_size'],
        hidden_size=config['model']['hidden_size'],
        n_qubits=config['model']['n_qubits'],
        n_quantum_layers=config['model']['n_quantum_layers'],
        output_size=config['model']['output_size'],
        use_quantum=True
    )
    
    quantum_trainer = Trainer(
        model=quantum_model,
        device=device,
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    quantum_history = quantum_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config['training']['epochs'],
        early_stopping_patience=config['training']['early_stopping_patience'],
        save_path=os.path.join(config['paths']['model_dir'], 'quantum_best.pth')
    )
    
    # Step 5: Evaluate and compare
    print("\n" + "=" * 60)
    print("Step 5: Evaluation")
    print("=" * 60)
    
    classical_metrics = classical_trainer.validate(test_loader)
    quantum_metrics = quantum_trainer.validate(test_loader)
    
    print("\nClassical Model:")
    print(f"  Test Loss: {classical_metrics['loss']:.4f}")
    print(f"  Test ADE: {classical_metrics['ade']:.4f} m")
    print(f"  Test FDE: {classical_metrics['fde']:.4f} m")
    
    print("\nQuantum-Enhanced Model:")
    print(f"  Test Loss: {quantum_metrics['loss']:.4f}")
    print(f"  Test ADE: {quantum_metrics['ade']:.4f} m")
    print(f"  Test FDE: {quantum_metrics['fde']:.4f} m")
    
    improvement = (classical_metrics['ade'] - quantum_metrics['ade']) / classical_metrics['ade'] * 100
    print(f"\nImprovement: {improvement:.2f}%")
    
    # Plot results
    print("\n" + "=" * 60)
    print("Step 6: Visualizing Results")
    print("=" * 60)
    
    plot_training_history(
        classical_history,
        save_path=os.path.join(config['paths']['model_dir'], 'classical_history.png')
    )
    
    plot_training_history(
        quantum_history,
        save_path=os.path.join(config['paths']['model_dir'], 'quantum_history.png')
    )
    
    print("\nTraining completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs("../data", exist_ok=True)
    os.makedirs("../models", exist_ok=True)
    os.makedirs("../logs", exist_ok=True)
    
    main()
