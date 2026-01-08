"""
Classical LSTM-based Trajectory Prediction Model

This module implements a classical LSTM neural network for predicting
vehicle trajectories based on historical position data.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class LSTMTrajectoryPredictor(nn.Module):
    """
    LSTM-based trajectory prediction model for autonomous vehicles.
    
    Args:
        input_size: Dimension of input features (e.g., x, y, velocity, heading)
        hidden_size: Number of LSTM hidden units
        num_layers: Number of LSTM layers
        output_size: Dimension of output (typically 2 for x, y coordinates)
        dropout: Dropout rate for regularization
    """
    
    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 2,
        dropout: float = 0.2
    ):
        super(LSTMTrajectoryPredictor, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)
        
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass of the model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            hidden: Optional hidden state tuple (h_n, c_n)
            
        Returns:
            output: Predicted trajectories of shape (batch_size, output_size)
            hidden: Updated hidden state tuple
        """
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Take the last time step
        last_output = lstm_out[:, -1, :]
        
        # Fully connected layers
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out, hidden
    
    def predict_sequence(
        self,
        x: torch.Tensor,
        future_steps: int = 10
    ) -> torch.Tensor:
        """
        Predict a sequence of future positions.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            future_steps: Number of future time steps to predict
            
        Returns:
            predictions: Predicted trajectory of shape (batch_size, future_steps, output_size)
        """
        self.eval()
        predictions = []
        
        with torch.no_grad():
            # Initial prediction
            current_input = x
            hidden = None
            
            for _ in range(future_steps):
                # Predict next position
                pred, hidden = self.forward(current_input, hidden)
                predictions.append(pred)
                
                # Update input: append prediction and remove oldest timestep
                # For simplicity, we only update position coordinates
                if current_input.size(1) > 1:
                    # Shift the sequence
                    next_input = current_input[:, 1:, :].clone()
                    # Create new timestep with predicted values
                    new_timestep = current_input[:, -1:, :].clone()
                    new_timestep[:, :, :self.output_size] = pred.unsqueeze(1)
                    current_input = torch.cat([next_input, new_timestep], dim=1)
                else:
                    # Update the single timestep
                    current_input[:, :, :self.output_size] = pred.unsqueeze(1)
        
        predictions = torch.stack(predictions, dim=1)
        return predictions


class TrajectoryTransformer(nn.Module):
    """
    Transformer-based trajectory prediction model.
    
    Uses self-attention mechanism for capturing long-range dependencies
    in trajectory sequences.
    """
    
    def __init__(
        self,
        input_size: int = 4,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 512,
        output_size: int = 2,
        dropout: float = 0.1
    ):
        super(TrajectoryTransformer, self).__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        self.output_size = output_size
        
        # Input embedding
        self.input_proj = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers
        )
        
        # Output projection
        self.output_proj = nn.Linear(d_model, output_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input of shape (batch_size, seq_len, input_size)
            
        Returns:
            output: Predictions of shape (batch_size, output_size)
        """
        # Input projection
        x = self.input_proj(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x)
        
        # Take the last timestep and project to output
        output = self.output_proj(x[:, -1, :])
        
        return output


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:x.size(1)].transpose(0, 1)
        return self.dropout(x)


def create_model(model_type: str = "lstm", **kwargs) -> nn.Module:
    """
    Factory function to create trajectory prediction models.
    
    Args:
        model_type: Type of model ("lstm" or "transformer")
        **kwargs: Additional arguments for model initialization
        
    Returns:
        Initialized model
    """
    if model_type.lower() == "lstm":
        return LSTMTrajectoryPredictor(**kwargs)
    elif model_type.lower() == "transformer":
        return TrajectoryTransformer(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
