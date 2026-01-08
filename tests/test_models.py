"""
Unit tests for trajectory prediction models.
"""

import pytest
import torch
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from classical.trajectory_lstm import LSTMTrajectoryPredictor, TrajectoryTransformer
from quantum.quantum_circuits import QuantumPathOptimizer
from hybrid.quantum_trajectory_model import QuantumTrajectoryPredictor
from data.data_utils import TrajectoryDataGenerator, TrajectoryPreprocessor


class TestClassicalModels:
    """Test classical trajectory prediction models."""
    
    def test_lstm_forward(self):
        """Test LSTM forward pass."""
        model = LSTMTrajectoryPredictor(
            input_size=4,
            hidden_size=64,
            num_layers=2,
            output_size=2
        )
        
        # Create dummy input
        batch_size = 8
        seq_len = 20
        x = torch.randn(batch_size, seq_len, 4)
        
        # Forward pass
        output, hidden = model(x)
        
        assert output.shape == (batch_size, 2)
        assert hidden[0].shape == (2, batch_size, 64)  # num_layers, batch, hidden_size
    
    def test_transformer_forward(self):
        """Test Transformer forward pass."""
        model = TrajectoryTransformer(
            input_size=4,
            d_model=128,
            nhead=4,
            num_encoder_layers=2,
            output_size=2
        )
        
        batch_size = 8
        seq_len = 20
        x = torch.randn(batch_size, seq_len, 4)
        
        output = model(x)
        
        assert output.shape == (batch_size, 2)
    
    def test_lstm_predict_sequence(self):
        """Test sequence prediction."""
        model = LSTMTrajectoryPredictor(input_size=4, hidden_size=64, output_size=2)
        
        x = torch.randn(4, 20, 4)
        predictions = model.predict_sequence(x, future_steps=10)
        
        assert predictions.shape == (4, 10, 2)


class TestQuantumModels:
    """Test quantum algorithms."""
    
    def test_quantum_path_optimizer_init(self):
        """Test quantum path optimizer initialization."""
        optimizer = QuantumPathOptimizer(n_qubits=4, n_layers=2)
        
        assert optimizer.n_qubits == 4
        assert optimizer.n_layers == 2
    
    def test_qaoa_circuit_creation(self):
        """Test QAOA circuit creation."""
        optimizer = QuantumPathOptimizer(n_qubits=4, n_layers=2)
        
        cost_matrix = np.random.rand(4, 4)
        params = np.random.rand(4)  # 2 * n_layers
        
        circuit = optimizer.create_qaoa_circuit(cost_matrix, params)
        
        assert circuit.num_qubits == 4
    
    def test_path_optimization(self):
        """Test path optimization (basic test)."""
        optimizer = QuantumPathOptimizer(n_qubits=4, n_layers=1)
        
        # Create simple waypoints
        waypoints = np.array([
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1]
        ])
        
        path, cost = optimizer.optimize_path(waypoints, max_iterations=10)
        
        assert isinstance(path, list)
        assert isinstance(cost, float)


class TestHybridModels:
    """Test hybrid quantum-classical models."""
    
    def test_quantum_trajectory_predictor_forward(self):
        """Test hybrid model forward pass."""
        model = QuantumTrajectoryPredictor(
            input_size=4,
            hidden_size=64,
            n_qubits=4,
            n_quantum_layers=1,
            output_size=2,
            use_quantum=True
        )
        
        batch_size = 4
        seq_len = 20
        x = torch.randn(batch_size, seq_len, 4)
        
        output = model(x)
        
        assert output.shape == (batch_size, 2)
    
    def test_quantum_vs_classical_mode(self):
        """Test model with and without quantum layer."""
        # Quantum mode
        model_quantum = QuantumTrajectoryPredictor(
            input_size=4,
            hidden_size=64,
            n_qubits=4,
            output_size=2,
            use_quantum=True
        )
        
        # Classical mode
        model_classical = QuantumTrajectoryPredictor(
            input_size=4,
            hidden_size=64,
            n_qubits=4,
            output_size=2,
            use_quantum=False
        )
        
        x = torch.randn(2, 20, 4)
        
        out_quantum = model_quantum(x)
        out_classical = model_classical(x)
        
        assert out_quantum.shape == out_classical.shape == (2, 2)


class TestDataUtils:
    """Test data generation and preprocessing."""
    
    def test_trajectory_generation(self):
        """Test trajectory generation."""
        generator = TrajectoryDataGenerator(dt=0.1)
        
        # Test straight trajectory
        traj = generator.generate_straight_trajectory(n_points=100)
        assert traj.shape == (100, 4)
        
        # Test lane change
        traj = generator.generate_lane_change(n_points=100)
        assert traj.shape == (100, 4)
        
        # Test turn
        traj = generator.generate_turn(n_points=100)
        assert traj.shape == (100, 4)
    
    def test_dataset_generation(self):
        """Test full dataset generation."""
        generator = TrajectoryDataGenerator(dt=0.1)
        
        trajectories, labels = generator.generate_dataset(n_samples=50)
        
        assert len(trajectories) == 50
        assert len(labels) == 50
        assert trajectories[0].shape[1] == 4
    
    def test_sequence_creation(self):
        """Test sequence creation for training."""
        preprocessor = TrajectoryPreprocessor(
            sequence_length=20,
            prediction_horizon=1,
            normalize=True
        )
        
        # Create dummy trajectories
        trajectories = np.random.randn(10, 100, 4)
        
        X, y = preprocessor.create_sequences(trajectories)
        
        assert X.shape[1] == 20  # sequence_length
        assert X.shape[2] == 4   # n_features
        assert y.shape[1] == 2   # output_size (x, y only)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
