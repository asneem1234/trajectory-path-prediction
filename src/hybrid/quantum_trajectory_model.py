"""
Hybrid Quantum-Classical Model for Trajectory Prediction

This module combines classical neural networks with quantum layers
for enhanced trajectory prediction capabilities.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple
import sys
sys.path.append('..')

from quantum.quantum_ml import QuantumLayer
from classical.trajectory_lstm import LSTMTrajectoryPredictor


class QuantumTrajectoryPredictor(nn.Module):
    """
    Hybrid quantum-classical model for trajectory prediction.
    
    Architecture:
    1. Classical LSTM for temporal feature extraction
    2. Quantum layer for quantum feature processing
    3. Classical dense layers for final prediction
    """
    
    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        n_qubits: int = 4,
        n_quantum_layers: int = 2,
        output_size: int = 2,
        use_quantum: bool = True
    ):
        """
        Initialize hybrid model.
        
        Args:
            input_size: Size of input features
            hidden_size: Hidden size for LSTM
            n_qubits: Number of qubits in quantum layer
            n_quantum_layers: Number of quantum circuit layers
            output_size: Output dimension
            use_quantum: Whether to use quantum layer (for ablation studies)
        """
        super(QuantumTrajectoryPredictor, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_qubits = n_qubits
        self.output_size = output_size
        self.use_quantum = use_quantum
        
        # Classical LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        
        # Quantum layer
        if use_quantum:
            self.quantum_layer = QuantumLayer(
                n_qubits=n_qubits,
                n_layers=n_quantum_layers,
                input_size=hidden_size,
                output_size=hidden_size // 2
            )
            decoder_input_size = hidden_size // 2
        else:
            decoder_input_size = hidden_size
        
        # Classical decoder
        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, output_size)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch_size, seq_len, input_size)
            
        Returns:
            Predictions of shape (batch_size, output_size)
        """
        # LSTM encoding
        lstm_out, _ = self.lstm(x)
        features = lstm_out[:, -1, :]  # Take last timestep
        
        # Quantum processing
        if self.use_quantum:
            quantum_features = self.quantum_layer(features)
        else:
            quantum_features = features
        
        # Classical decoding
        output = self.decoder(quantum_features)
        
        return output
    
    def predict_trajectory(
        self,
        x: torch.Tensor,
        future_steps: int = 10
    ) -> torch.Tensor:
        """
        Predict future trajectory sequence.
        
        Args:
            x: Input sequence
            future_steps: Number of steps to predict
            
        Returns:
            Predicted trajectory
        """
        self.eval()
        predictions = []
        
        with torch.no_grad():
            current_input = x.clone()
            
            for _ in range(future_steps):
                # Predict next position
                pred = self.forward(current_input)
                predictions.append(pred)
                
                # Update input sequence
                # Create new timestep with prediction
                new_timestep = current_input[:, -1:, :].clone()
                new_timestep[:, :, :self.output_size] = pred.unsqueeze(1)
                
                # Shift sequence forward
                current_input = torch.cat([
                    current_input[:, 1:, :],
                    new_timestep
                ], dim=1)
        
        predictions = torch.stack(predictions, dim=1)
        return predictions


class QuantumEnhancedTransformer(nn.Module):
    """
    Transformer model with quantum attention mechanism.
    """
    
    def __init__(
        self,
        input_size: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        n_qubits: int = 4,
        num_layers: int = 2,
        output_size: int = 2
    ):
        super(QuantumEnhancedTransformer, self).__init__()
        
        self.input_proj = nn.Linear(input_size, d_model)
        
        # Classical transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Quantum processing layer
        self.quantum_layer = QuantumLayer(
            n_qubits=n_qubits,
            n_layers=2,
            input_size=d_model,
            output_size=d_model // 2
        )
        
        # Output projection
        self.output_proj = nn.Linear(d_model // 2, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Input projection
        x = self.input_proj(x)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Take last token
        x = x[:, -1, :]
        
        # Quantum processing
        x = self.quantum_layer(x)
        
        # Output projection
        output = self.output_proj(x)
        
        return output


class EnsembleQuantumClassical(nn.Module):
    """
    Ensemble model combining multiple quantum and classical predictors.
    """
    
    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 64,
        n_qubits: int = 4,
        output_size: int = 2,
        n_models: int = 3
    ):
        super(EnsembleQuantumClassical, self).__init__()
        
        self.models = nn.ModuleList()
        
        # Create ensemble of hybrid models
        for i in range(n_models):
            use_quantum = (i % 2 == 0)  # Alternate quantum/classical
            model = QuantumTrajectoryPredictor(
                input_size=input_size,
                hidden_size=hidden_size,
                n_qubits=n_qubits,
                output_size=output_size,
                use_quantum=use_quantum
            )
            self.models.append(model)
        
        # Attention weights for ensemble
        self.attention = nn.Linear(n_models, n_models)
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ensemble."""
        # Get predictions from all models
        predictions = []
        for model in self.models:
            pred = model(x)
            predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=1)  # (batch, n_models, output_size)
        
        # Compute attention weights
        # Use mean of predictions as query
        query = predictions.mean(dim=2)  # (batch, n_models)
        weights = self.softmax(self.attention(query))  # (batch, n_models)
        
        # Weighted average
        weights = weights.unsqueeze(2)  # (batch, n_models, 1)
        output = (predictions * weights).sum(dim=1)  # (batch, output_size)
        
        return output


def create_hybrid_model(
    model_type: str = "quantum_lstm",
    **kwargs
) -> nn.Module:
    """
    Factory function for creating hybrid models.
    
    Args:
        model_type: Type of hybrid model
        **kwargs: Model parameters
        
    Returns:
        Hybrid model instance
    """
    if model_type == "quantum_lstm":
        return QuantumTrajectoryPredictor(**kwargs)
    elif model_type == "quantum_transformer":
        return QuantumEnhancedTransformer(**kwargs)
    elif model_type == "ensemble":
        return EnsembleQuantumClassical(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
