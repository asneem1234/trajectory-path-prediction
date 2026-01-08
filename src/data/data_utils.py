"""
Data generation and preprocessing utilities for trajectory prediction.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, List
from sklearn.preprocessing import StandardScaler
import torch


class TrajectoryDataGenerator:
    """
    Generate synthetic trajectory data for self-driving cars.
    
    Simulates various driving scenarios:
    - Straight line motion
    - Lane changes
    - Turns
    - Stop-and-go traffic
    """
    
    def __init__(self, dt: float = 0.1):
        """
        Initialize data generator.
        
        Args:
            dt: Time step in seconds
        """
        self.dt = dt
        
    def generate_straight_trajectory(
        self,
        n_points: int = 100,
        velocity: float = 10.0,
        noise_std: float = 0.1
    ) -> np.ndarray:
        """Generate straight line trajectory."""
        t = np.arange(n_points) * self.dt
        x = velocity * t + np.random.normal(0, noise_std, n_points)
        y = np.random.normal(0, noise_std, n_points)
        vx = np.ones(n_points) * velocity + np.random.normal(0, noise_std * 0.1, n_points)
        vy = np.random.normal(0, noise_std * 0.1, n_points)
        
        trajectory = np.stack([x, y, vx, vy], axis=1)
        return trajectory
    
    def generate_lane_change(
        self,
        n_points: int = 100,
        velocity: float = 10.0,
        lane_width: float = 3.5,
        change_duration: int = 30
    ) -> np.ndarray:
        """Generate lane change trajectory."""
        t = np.arange(n_points) * self.dt
        x = velocity * t
        
        # Smooth lane change using sigmoid
        y = np.zeros(n_points)
        start_idx = n_points // 3
        end_idx = start_idx + change_duration
        
        for i in range(start_idx, min(end_idx, n_points)):
            progress = (i - start_idx) / change_duration
            y[i] = lane_width * (1 / (1 + np.exp(-10 * (progress - 0.5))))
        
        y[end_idx:] = lane_width
        
        # Add noise
        y += np.random.normal(0, 0.1, n_points)
        
        # Compute velocities
        vx = np.gradient(x) / self.dt
        vy = np.gradient(y) / self.dt
        
        trajectory = np.stack([x, y, vx, vy], axis=1)
        return trajectory
    
    def generate_turn(
        self,
        n_points: int = 100,
        velocity: float = 8.0,
        radius: float = 10.0,
        angle: float = np.pi / 2
    ) -> np.ndarray:
        """Generate turning trajectory."""
        theta = np.linspace(0, angle, n_points)
        
        x = radius * np.sin(theta)
        y = radius * (1 - np.cos(theta))
        
        # Add noise
        x += np.random.normal(0, 0.1, n_points)
        y += np.random.normal(0, 0.1, n_points)
        
        # Compute velocities
        vx = np.gradient(x) / self.dt
        vy = np.gradient(y) / self.dt
        
        trajectory = np.stack([x, y, vx, vy], axis=1)
        return trajectory
    
    def generate_dataset(
        self,
        n_samples: int = 1000,
        scenario_distribution: Optional[dict] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Generate mixed dataset with different scenarios.
        
        Args:
            n_samples: Number of trajectories to generate
            scenario_distribution: Distribution of scenarios
            
        Returns:
            trajectories: Array of trajectories
            labels: Scenario labels
        """
        if scenario_distribution is None:
            scenario_distribution = {
                'straight': 0.4,
                'lane_change': 0.3,
                'turn': 0.3
            }
        
        trajectories = []
        labels = []
        
        for _ in range(n_samples):
            # Sample scenario
            scenario = np.random.choice(
                list(scenario_distribution.keys()),
                p=list(scenario_distribution.values())
            )
            
            # Generate trajectory
            if scenario == 'straight':
                traj = self.generate_straight_trajectory()
            elif scenario == 'lane_change':
                traj = self.generate_lane_change()
            elif scenario == 'turn':
                traj = self.generate_turn()
            
            trajectories.append(traj)
            labels.append(scenario)
        
        return np.array(trajectories), labels


class TrajectoryPreprocessor:
    """
    Preprocess trajectory data for model training.
    """
    
    def __init__(
        self,
        sequence_length: int = 20,
        prediction_horizon: int = 10,
        normalize: bool = True
    ):
        """
        Initialize preprocessor.
        
        Args:
            sequence_length: Length of input sequence
            prediction_horizon: Number of future steps to predict
            normalize: Whether to normalize data
        """
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        
    def create_sequences(
        self,
        trajectories: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create input-output sequences from trajectories.
        
        Args:
            trajectories: Array of shape (n_samples, n_points, n_features)
            
        Returns:
            X: Input sequences (n_sequences, sequence_length, n_features)
            y: Target positions (n_sequences, prediction_horizon, 2)
        """
        X, y = [], []
        
        for traj in trajectories:
            n_points = len(traj)
            
            # Create sliding windows
            for i in range(n_points - self.sequence_length - self.prediction_horizon):
                # Input sequence
                seq = traj[i:i + self.sequence_length]
                
                # Target (future positions)
                target_idx = i + self.sequence_length
                target = traj[target_idx:target_idx + self.prediction_horizon, :2]  # Only x, y
                
                # For single-step prediction, take last point
                if self.prediction_horizon == 1:
                    target = target[0]
                
                X.append(seq)
                y.append(target)
        
        X = np.array(X)
        y = np.array(y)
        
        # Normalize
        if self.normalize and self.scaler is not None:
            original_shape = X.shape
            X_flat = X.reshape(-1, X.shape[-1])
            X_flat = self.scaler.fit_transform(X_flat)
            X = X_flat.reshape(original_shape)
        
        return X, y
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse normalize data."""
        if self.scaler is not None:
            original_shape = data.shape
            data_flat = data.reshape(-1, 2)  # Assuming 2D positions
            
            # Create full feature vector for inverse transform
            full_features = np.zeros((data_flat.shape[0], self.scaler.n_features_in_))
            full_features[:, :2] = data_flat
            
            full_features = self.scaler.inverse_transform(full_features)
            data_flat = full_features[:, :2]
            
            data = data_flat.reshape(original_shape)
        
        return data


def load_real_trajectory_data(
    file_path: str,
    format: str = 'csv'
) -> pd.DataFrame:
    """
    Load real trajectory data from file.
    
    Supports various formats used in autonomous driving datasets:
    - NGSIM
    - HighD
    - nuScenes
    
    Args:
        file_path: Path to data file
        format: Data format
        
    Returns:
        DataFrame with trajectory data
    """
    if format == 'csv':
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    return df


def split_train_val_test(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        X: Input data
        y: Target data
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    n_samples = len(X)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    # Shuffle indices
    indices = np.random.permutation(n_samples)
    
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    return X_train, X_val, X_test, y_train, y_val, y_test
