"""Main package initialization."""

__version__ = "0.1.0"
__author__ = "Your Name"

from .classical import (
    LSTMTrajectoryPredictor,
    TrajectoryTransformer,
    Trainer,
    TrajectoryDataset
)
from .quantum import (
    QuantumPathOptimizer,
    QuantumLayer,
    create_quantum_optimizer
)
from .hybrid import (
    QuantumTrajectoryPredictor,
    create_hybrid_model
)
from .data import (
    TrajectoryDataGenerator,
    TrajectoryPreprocessor
)
from .utils import (
    plot_trajectory,
    plot_training_history
)

__all__ = [
    'LSTMTrajectoryPredictor',
    'TrajectoryTransformer',
    'Trainer',
    'TrajectoryDataset',
    'QuantumPathOptimizer',
    'QuantumLayer',
    'create_quantum_optimizer',
    'QuantumTrajectoryPredictor',
    'create_hybrid_model',
    'TrajectoryDataGenerator',
    'TrajectoryPreprocessor',
    'plot_trajectory',
    'plot_training_history'
]
