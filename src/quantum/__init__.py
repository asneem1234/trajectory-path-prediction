"""Quantum algorithms package for trajectory optimization."""

from .quantum_circuits import (
    QuantumPathOptimizer,
    QuantumFeatureMap,
    VariationalQuantumCircuit,
    create_quantum_optimizer
)
from .quantum_ml import (
    QuantumLayer,
    QuantumConvolutionalLayer,
    QuantumRecurrentLayer,
    create_quantum_layer
)

__all__ = [
    'QuantumPathOptimizer',
    'QuantumFeatureMap',
    'VariationalQuantumCircuit',
    'create_quantum_optimizer',
    'QuantumLayer',
    'QuantumConvolutionalLayer',
    'QuantumRecurrentLayer',
    'create_quantum_layer'
]
