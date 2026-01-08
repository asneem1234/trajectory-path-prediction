"""
Quantum Machine Learning models using Pennylane.

This module implements quantum neural networks and variational circuits
that can be integrated with PyTorch for hybrid quantum-classical learning.
"""

import pennylane as qml
import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Optional


class QuantumLayer(nn.Module):
    """
    Quantum layer that can be integrated into PyTorch models.
    
    Uses Pennylane for quantum computations with automatic differentiation.
    """
    
    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 2,
        input_size: int = 4,
        output_size: int = 2
    ):
        """
        Initialize quantum layer.
        
        Args:
            n_qubits: Number of qubits
            n_layers: Number of quantum layers
            input_size: Size of classical input
            output_size: Size of classical output
        """
        super(QuantumLayer, self).__init__()
        
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.input_size = input_size
        self.output_size = output_size
        
        # Quantum device
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        # Number of parameters in quantum circuit
        self.n_params = n_layers * n_qubits * 3
        
        # Initialize quantum parameters
        self.q_params = nn.Parameter(
            torch.randn(self.n_params) * 0.01
        )
        
        # Classical pre-processing
        self.input_proj = nn.Linear(input_size, n_qubits)
        
        # Classical post-processing
        self.output_proj = nn.Linear(n_qubits, output_size)
        
        # Create quantum circuit
        self.qnode = qml.QNode(self._quantum_circuit, self.dev, interface='torch')
        
    def _quantum_circuit(self, inputs, weights):
        """
        Define the quantum circuit.
        
        Args:
            inputs: Classical inputs encoded into quantum state
            weights: Trainable quantum parameters
        """
        # Encode inputs
        for i in range(self.n_qubits):
            qml.RY(inputs[i], wires=i)
        
        # Variational layers
        for layer in range(self.n_layers):
            # Rotation gates
            for i in range(self.n_qubits):
                qml.RX(weights[layer * self.n_qubits * 3 + i * 3], wires=i)
                qml.RY(weights[layer * self.n_qubits * 3 + i * 3 + 1], wires=i)
                qml.RZ(weights[layer * self.n_qubits * 3 + i * 3 + 2], wires=i)
            
            # Entangling gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Circular entanglement
            if self.n_qubits > 2:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Measurements
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through quantum layer.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        batch_size = x.shape[0]
        
        # Pre-process input
        x_encoded = self.input_proj(x)
        x_encoded = torch.tanh(x_encoded)  # Normalize to [-1, 1]
        
        # Process through quantum circuit
        q_out = []
        for i in range(batch_size):
            result = self.qnode(x_encoded[i], self.q_params)
            q_out.append(torch.stack(result))
        
        q_out = torch.stack(q_out)
        
        # Post-process output
        output = self.output_proj(q_out)
        
        return output


class QuantumConvolutionalLayer(nn.Module):
    """
    Quantum convolutional layer for processing spatial trajectory data.
    """
    
    def __init__(
        self,
        n_qubits: int = 4,
        stride: int = 1
    ):
        super(QuantumConvolutionalLayer, self).__init__()
        
        self.n_qubits = n_qubits
        self.stride = stride
        
        # Quantum device
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        # Parameters for quantum convolution
        self.n_params = n_qubits * 2
        self.q_params = nn.Parameter(
            torch.randn(self.n_params) * 0.01
        )
        
        self.qnode = qml.QNode(self._quantum_conv_circuit, self.dev, interface='torch')
    
    def _quantum_conv_circuit(self, inputs, weights):
        """Quantum convolution circuit."""
        # Encode inputs
        for i in range(len(inputs)):
            qml.RY(inputs[i], wires=i)
        
        # Quantum convolution
        for i in range(self.n_qubits - 1):
            qml.CRX(weights[i * 2], wires=[i, i + 1])
            qml.CRY(weights[i * 2 + 1], wires=[i, i + 1])
        
        # Measure
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Apply quantum convolution with stride
        batch_size, seq_len, features = x.shape
        
        outputs = []
        for b in range(batch_size):
            seq_outputs = []
            for i in range(0, seq_len - self.n_qubits + 1, self.stride):
                # Extract window
                window = x[b, i:i + self.n_qubits, 0]  # Use first feature
                
                # Apply quantum circuit
                result = self.qnode(window, self.q_params)
                seq_outputs.append(torch.stack(result))
            
            outputs.append(torch.stack(seq_outputs))
        
        return torch.stack(outputs)


class QuantumRecurrentLayer(nn.Module):
    """
    Quantum recurrent layer for sequential trajectory data.
    
    Implements a quantum analog of LSTM/GRU for temporal modeling.
    """
    
    def __init__(
        self,
        n_qubits: int = 4,
        input_size: int = 2
    ):
        super(QuantumRecurrentLayer, self).__init__()
        
        self.n_qubits = n_qubits
        self.input_size = input_size
        
        # Quantum device
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        # Parameters
        self.n_params = n_qubits * 4
        self.q_params = nn.Parameter(
            torch.randn(self.n_params) * 0.01
        )
        
        # Classical layers
        self.input_proj = nn.Linear(input_size, n_qubits)
        
        self.qnode = qml.QNode(self._quantum_rnn_circuit, self.dev, interface='torch')
    
    def _quantum_rnn_circuit(self, inputs, hidden, weights):
        """Quantum RNN circuit."""
        # Encode current input
        for i in range(len(inputs)):
            qml.RY(inputs[i], wires=i)
        
        # Encode hidden state
        for i in range(len(hidden)):
            qml.RZ(hidden[i], wires=i)
        
        # Quantum gates (forget, input, output gates analog)
        idx = 0
        for gate_type in range(3):
            for i in range(self.n_qubits):
                qml.RY(weights[idx], wires=i)
                idx += 1
            
            # Entanglement
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through quantum RNN.
        
        Args:
            x: Input of shape (batch_size, seq_len, input_size)
            hidden: Hidden state of shape (batch_size, n_qubits)
            
        Returns:
            output: Output sequence
            hidden: Final hidden state
        """
        batch_size, seq_len, _ = x.shape
        
        # Initialize hidden state
        if hidden is None:
            hidden = torch.zeros(batch_size, self.n_qubits)
        
        outputs = []
        
        for t in range(seq_len):
            # Get current input
            x_t = x[:, t, :]
            x_encoded = self.input_proj(x_t)
            x_encoded = torch.tanh(x_encoded)
            
            # Process each sample in batch
            batch_outputs = []
            batch_hidden = []
            
            for b in range(batch_size):
                result = self.qnode(
                    x_encoded[b],
                    hidden[b],
                    self.q_params
                )
                result_tensor = torch.stack(result)
                batch_outputs.append(result_tensor)
                batch_hidden.append(result_tensor)
            
            hidden = torch.stack(batch_hidden)
            outputs.append(torch.stack(batch_outputs))
        
        outputs = torch.stack(outputs, dim=1)
        
        return outputs, hidden


def create_quantum_layer(
    layer_type: str = "dense",
    **kwargs
) -> nn.Module:
    """
    Factory function for creating quantum layers.
    
    Args:
        layer_type: Type of quantum layer ('dense', 'conv', 'recurrent')
        **kwargs: Additional parameters
        
    Returns:
        Quantum layer instance
    """
    if layer_type == "dense":
        return QuantumLayer(**kwargs)
    elif layer_type == "conv":
        return QuantumConvolutionalLayer(**kwargs)
    elif layer_type == "recurrent":
        return QuantumRecurrentLayer(**kwargs)
    else:
        raise ValueError(f"Unknown layer type: {layer_type}")
