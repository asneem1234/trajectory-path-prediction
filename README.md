# Quantum-Enhanced Trajectory Path Prediction for Self-Driving Cars

A hybrid classical-quantum machine learning system for predicting and planning vehicle trajectories in autonomous driving scenarios.

## Overview

This project combines classical deep learning approaches with quantum computing algorithms to enhance trajectory prediction for self-driving vehicles. The system uses:

- **Classical Neural Networks**: LSTM/Transformer models for sequence prediction
- **Quantum Algorithms**: Quantum optimization and quantum machine learning for path planning
- **Hybrid Architecture**: Integration of quantum circuits into classical ML pipelines
- **Dataset**: NGSIM US 101 - real-world vehicle trajectory data from California freeway

## Features

- 🚗 Vehicle trajectory prediction using NGSIM US 101 real-world dataset
- 🔮 Quantum-enhanced path optimization
- 🧠 Hybrid quantum-classical neural networks
- 📊 Comprehensive evaluation metrics (ADE/FDE)
- 🎯 Real-time inference capabilities
- 🛣️ Real highway driving scenarios (lane changes, car-following)
- 📈 High-frequency data at 10 Hz sampling rate

## Project Structure

```
trajectory-path-prediction/
├── src/
│   ├── classical/          # Classical ML models
│   ├── quantum/            # Quantum algorithms
│   ├── hybrid/             # Hybrid quantum-classical models
│   ├── data/               # Data processing utilities
│   └── utils/              # Helper functions
├── notebooks/              # Jupyter notebooks for experiments
├── data/                   # Dataset storage
├── models/                 # Saved model checkpoints
├── configs/                # Configuration files
└── tests/                  # Unit tests
```

## Installation

```bash
pip install -r requirements.txt
```

## Quantum Computing Frameworks

This project supports multiple quantum computing frameworks:
- **Qiskit**: IBM's quantum computing SDK
- **Pennylane**: Differentiable quantum computing
- **Cirq**: Google's quantum computing library

## Quick Start

```python
from src.hybrid.quantum_trajectory_model import QuantumTrajectoryPredictor

# Initialize model
model = QuantumTrajectoryPredictor(n_qubits=4)

# Train on trajectory data
model.fit(X_train, y_train)

# Predict future trajectories
predictions = model.predict(X_test)
```

## Usage Examples

See the `notebooks/` directory for detailed examples:
- `01_data_exploration.ipynb`: Dataset analysis
- `02_classical_baseline.ipynb`: Classical trajectory prediction
- `03_quantum_optimization.ipynb`: Quantum path optimization
- `04_hybrid_model.ipynb`: Hybrid quantum-classical approach

## Requirements

- Python 3.9+
- PyTorch 2.0+
- Qiskit 1.0+
- Pennylane 0.35+
- NumPy, Pandas, Matplotlib

## License

MIT License

## Citation

If you use this project in your research, please cite:
```
@software{quantum_trajectory_prediction,
  title={Quantum-Enhanced Trajectory Path Prediction for Self-Driving Cars},
  year={2026}
}
```
