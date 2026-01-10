# Getting Started Guide

## Installation

### 1. Clone the Repository

```bash
cd d:/trajectory-path-prediction
```

### 2. Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: Quantum computing packages (Qiskit, Pennylane) may take some time to install.

### 4. Verify Installation

```python
python -c "import torch; import qiskit; import pennylane; print('All dependencies installed successfully!')"
```

## Dataset Setup

### NGSIM US 101 Dataset

This project uses the **NGSIM US 101 vehicle trajectory dataset** - real-world freeway traffic data.

**Dataset Already Included:**
The dataset is located in the `data/` folder:
- `trajectories-0750am-0805am.txt` - Main trajectory data
- `trajectory-data-dictionary.htm` - Data format documentation

**Loading the Data:**
```python
from src.data.ngsim_loader import load_ngsim_us101

# Load and prepare the dataset
X, y, vehicle_ids = load_ngsim_us101()
```

**Dataset Details:**
- Location: US 101 Highway, Los Angeles
- ~6,000 real vehicle trajectories
- 10 Hz sampling (high frequency)
- 30-frame observation (3 sec) + 50-frame prediction (5 sec)
- Lane changes, car-following, and merging scenarios

## Quick Start

### Option 1: Run Training Script

```bash
python train.py
```

This will:
- Download ETH/UCY dataset (if not already present)
- Preprocess trajectory data
- Train both classical and quantum models
- Compare results
- Save models to `models/` directory

### Option 2: Use Jupyter Notebooks

```bash
jupyter notebook
```

Then navigate to the `notebooks/` directory and open:
- `01_getting_started.ipynb` - Quick introduction
- `02_classical_baseline.ipynb` - Classical models
- `03_quantum_optimization.ipynb` - Quantum algorithms
- `04_hybrid_model.ipynb` - Full hybrid model

### Option 3: Interactive Python

```python
import sys
sys.path.append('src')

from data.data_utils import TrajectoryDataGenerator
from hybrid.quantum_trajectory_model import QuantumTrajectoryPredictor
import torch

# Generate sample data
generator = TrajectoryDataGenerator()
trajectories, labels = generator.generate_dataset(n_samples=100)

print(f"Generated {len(trajectories)} trajectories")
print(f"Trajectory shape: {trajectories[0].shape}")

# Create hybrid model
model = QuantumTrajectoryPredictor(
    input_size=4,
    hidden_size=64,
    n_qubits=4,
    n_quantum_layers=2,
    output_size=2
)

print(f"Model created: {model.__class__.__name__}")
```

## Project Components

### 1. Classical Models
- **LSTM**: Long Short-Term Memory networks for sequence modeling
- **Transformer**: Self-attention mechanism for trajectory prediction

### 2. Quantum Algorithms
- **QAOA**: Quantum Approximate Optimization Algorithm for path planning
- **Quantum Feature Maps**: Encode classical data into quantum states
- **Variational Circuits**: Parameterized quantum circuits for optimization

### 3. Hybrid Models
- **Quantum-LSTM**: LSTM encoder + Quantum layer + Classical decoder
- **Quantum-Transformer**: Transformer with quantum attention
- **Ensemble**: Multiple quantum and classical models combined

## Configuration

Edit `configs/default_config.yaml` to customize:

```yaml
model:
  type: "quantum_lstm"
  hidden_size: 128
  n_qubits: 4
  
training:
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
```

## Understanding the Pipeline

### 1. Data Generation

```python
from src.data.data_utils import TrajectoryDataGenerator

generator = TrajectoryDataGenerator(dt=0.1)

# Generate different scenarios
straight = generator.generate_straight_trajectory(n_points=100, velocity=10.0)
lane_change = generator.generate_lane_change(n_points=100)
turn = generator.generate_turn(n_points=100, radius=10.0)
```

### 2. Data Preprocessing

```python
from src.data.data_utils import TrajectoryPreprocessor

preprocessor = TrajectoryPreprocessor(
    sequence_length=20,      # Use 20 past points
    prediction_horizon=10,   # Predict 10 future points
    normalize=True
)

X, y = preprocessor.create_sequences(trajectories)
```

### 3. Model Training

```python
from src.classical.trainer import Trainer

trainer = Trainer(model=model, device='cuda')
history = trainer.fit(
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=100
)
```

### 4. Evaluation

```python
metrics = trainer.validate(test_loader)
print(f"Test ADE: {metrics['ade']:.4f} m")
print(f"Test FDE: {metrics['fde']:.4f} m")
```

## Metrics Explained

- **ADE (Average Displacement Error)**: Average distance between predicted and ground truth positions across all time steps
- **FDE (Final Displacement Error)**: Distance between predicted and ground truth position at the final time step
- **Loss**: Mean Squared Error (MSE) between predictions and targets

## Troubleshooting

### CUDA Out of Memory
```yaml
# In config file, reduce:
training:
  batch_size: 16  # Reduce from 32
model:
  hidden_size: 64  # Reduce from 128
```

### Quantum Circuit Too Slow
```yaml
quantum:
  backend: "aer_simulator"  # Use simulator
  shots: 512  # Reduce from 1024
model:
  n_qubits: 3  # Reduce from 4
```

### Import Errors
```bash
# Reinstall package in development mode
pip install -e .
```

## Next Steps

1. **Experiment with different models**: Try LSTM, Transformer, or Ensemble
2. **Tune hyperparameters**: Adjust learning rate, batch size, quantum layers
3. **Use real data**: Load actual trajectory datasets (NGSIM, nuScenes)
4. **Visualize results**: Use the visualization utilities in `src/utils/`
5. **Optimize quantum circuits**: Experiment with different quantum algorithms

## Resources

- **Qiskit Tutorials**: https://qiskit.org/documentation/
- **Pennylane Demos**: https://pennylane.ai/qml/demonstrations.html
- **PyTorch Tutorials**: https://pytorch.org/tutorials/

## Support

For issues or questions:
1. Check the documentation in `ARCHITECTURE.md`
2. Review example notebooks in `notebooks/`
3. Run tests: `pytest tests/ -v`
