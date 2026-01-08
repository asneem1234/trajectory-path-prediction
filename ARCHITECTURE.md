# Project Structure

```
trajectory-path-prediction/
│
├── src/                          # Source code
│   ├── classical/                # Classical ML models
│   │   ├── __init__.py
│   │   ├── trajectory_lstm.py    # LSTM & Transformer models
│   │   └── trainer.py            # Training utilities
│   │
│   ├── quantum/                  # Quantum algorithms
│   │   ├── __init__.py
│   │   ├── quantum_circuits.py   # QAOA, VQE circuits
│   │   └── quantum_ml.py         # Quantum ML layers (Pennylane)
│   │
│   ├── hybrid/                   # Hybrid models
│   │   ├── __init__.py
│   │   └── quantum_trajectory_model.py  # Quantum-classical integration
│   │
│   ├── data/                     # Data utilities
│   │   ├── __init__.py
│   │   └── data_utils.py         # Data generation & preprocessing
│   │
│   └── utils/                    # Utilities
│       ├── __init__.py
│       └── visualization.py      # Plotting functions
│
├── notebooks/                    # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_classical_baseline.ipynb
│   ├── 03_quantum_optimization.ipynb
│   └── 04_hybrid_model.ipynb
│
├── configs/                      # Configuration files
│   └── default_config.yaml
│
├── tests/                        # Unit tests
│   └── test_models.py
│
├── data/                         # Data directory
│   └── .gitkeep
│
├── models/                       # Saved models
│   └── .gitkeep
│
├── train.py                      # Training script
├── requirements.txt              # Dependencies
├── setup.py                      # Package setup
├── .gitignore
└── README.md
```

## Key Components

### Classical Models (`src/classical/`)
- **trajectory_lstm.py**: LSTM and Transformer architectures for trajectory prediction
- **trainer.py**: Training loop, evaluation metrics (ADE, FDE)

### Quantum Algorithms (`src/quantum/`)
- **quantum_circuits.py**: 
  - QAOA for path optimization
  - VQE for optimization problems
  - Quantum feature maps
- **quantum_ml.py**:
  - Quantum layers (Pennylane)
  - Quantum convolutional layers
  - Quantum recurrent layers

### Hybrid Models (`src/hybrid/`)
- **quantum_trajectory_model.py**:
  - Combines LSTM with quantum layers
  - Quantum-enhanced Transformer
  - Ensemble models

### Data Utilities (`src/data/`)
- **data_utils.py**:
  - Synthetic trajectory generation (straight, lane change, turns)
  - Data preprocessing and normalization
  - Train/val/test splitting

## Usage Examples

### 1. Training a Model

```bash
python train.py
```

### 2. Using in Code

```python
from src.hybrid.quantum_trajectory_model import QuantumTrajectoryPredictor
from src.data.data_utils import TrajectoryDataGenerator

# Generate data
generator = TrajectoryDataGenerator()
trajectories, _ = generator.generate_dataset(n_samples=1000)

# Create model
model = QuantumTrajectoryPredictor(
    input_size=4,
    hidden_size=64,
    n_qubits=4,
    output_size=2
)

# Train (see train.py for full example)
```

### 3. Quantum Path Optimization

```python
from src.quantum.quantum_circuits import QuantumPathOptimizer

optimizer = QuantumPathOptimizer(n_qubits=4, n_layers=2)

waypoints = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
optimal_path, cost = optimizer.optimize_path(waypoints)
```

## Testing

Run tests:
```bash
pytest tests/ -v
```

## Configuration

Edit `configs/default_config.yaml` to change:
- Model architecture
- Training hyperparameters
- Quantum circuit parameters
- Data generation settings
