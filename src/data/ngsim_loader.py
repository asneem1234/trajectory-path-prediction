"""
NGSIM (Next Generation Simulation) Vehicle Trajectory Dataset Loader

This module provides utilities for loading and processing the NGSIM US 101 dataset,
containing real-world vehicle trajectories from a California freeway.

Dataset Information:
- Location: US 101 Highway, Los Angeles, California
- Time period: 7:50 AM - 8:35 AM (45 minutes)
- ~6,000 vehicles tracked
- Sampling rate: 10 Hz (0.1 second intervals)
- 18 columns including: position, velocity, acceleration, lane, vehicle interactions

Data Format:
Vehicle_ID, Frame_ID, Total_Frames, Global_Time, Local_X, Local_Y, Global_X, Global_Y,
Vehicle_Length, Vehicle_Width, Vehicle_Class, Velocity, Acceleration, Lane_ID,
Preceding_Vehicle, Following_Vehicle, Spacing, Headway

Source: FHWA Next Generation Simulation Program
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import warnings


class NGSIMLoader:
    """
    Load and preprocess NGSIM vehicle trajectory dataset (US 101).
    """
    
    # Column names for NGSIM data
    COLUMN_NAMES = [
        'Vehicle_ID',       # Vehicle identification number
        'Frame_ID',         # Frame identification (1/10 second)
        'Total_Frames',     # Total frames vehicle appears
        'Global_Time',      # Epoch time in milliseconds
        'Local_X',          # Lateral position (feet)
        'Local_Y',          # Longitudinal position (feet)
        'Global_X',         # Global X coordinate (feet)
        'Global_Y',         # Global Y coordinate (feet)
        'v_Length',         # Vehicle length (feet)
        'v_Width',          # Vehicle width (feet)
        'v_Class',          # Vehicle class (1=motorcycle, 2=auto, 3=truck)
        'v_Vel',            # Velocity (feet/second)
        'v_Acc',            # Acceleration (feet/second²)
        'Lane_ID',          # Lane number (1=leftmost)
        'Preceding',        # Preceding vehicle ID
        'Following',        # Following vehicle ID
        'Space_Headway',    # Distance to preceding vehicle (feet)
        'Time_Headway'      # Time to preceding vehicle (seconds)
    ]
    
    def __init__(self, data_path: str = './data/trajectories-0750am-0805am.txt'):
        """
        Initialize NGSIM dataset loader.
        
        Args:
            data_path: Path to NGSIM trajectory data file
        """
        self.data_path = Path(data_path)
        self.dt = 0.1  # Time step (seconds) - 10 Hz
        self.feet_to_meters = 0.3048  # Conversion factor
        
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"NGSIM data file not found: {self.data_path}\n"
                f"Please ensure the dataset is in the correct location."
            )
    
    def load_data(self, use_meters: bool = True) -> pd.DataFrame:
        """
        Load NGSIM trajectory data from file.
        
        Args:
            use_meters: Convert positions from feet to meters
            
        Returns:
            DataFrame with trajectory data
        """
        print(f"Loading NGSIM data from {self.data_path}...")
        
        # Read CSV with specified column names
        df = pd.read_csv(
            self.data_path,
            names=self.COLUMN_NAMES,
            dtype={
                'Vehicle_ID': int,
                'Frame_ID': int,
                'Total_Frames': int,
                'Global_Time': int,
                'Local_X': float,
                'Local_Y': float,
                'Global_X': float,
                'Global_Y': float,
                'v_Length': float,
                'v_Width': float,
                'v_Class': int,
                'v_Vel': float,
                'v_Acc': float,
                'Lane_ID': int,
                'Preceding': int,
                'Following': int,
                'Space_Headway': float,
                'Time_Headway': float
            }
        )
        
        # Convert feet to meters if requested
        if use_meters:
            df['Local_X'] = df['Local_X'] * self.feet_to_meters
            df['Local_Y'] = df['Local_Y'] * self.feet_to_meters
            df['Global_X'] = df['Global_X'] * self.feet_to_meters
            df['Global_Y'] = df['Global_Y'] * self.feet_to_meters
            df['v_Length'] = df['v_Length'] * self.feet_to_meters
            df['v_Width'] = df['v_Width'] * self.feet_to_meters
            df['v_Vel'] = df['v_Vel'] * self.feet_to_meters  # m/s
            df['v_Acc'] = df['v_Acc'] * self.feet_to_meters  # m/s²
            df['Space_Headway'] = df['Space_Headway'] * self.feet_to_meters
        
        print(f"Loaded {len(df)} data points for {df['Vehicle_ID'].nunique()} vehicles")
        
        return df
    
    def extract_trajectories(
        self,
        df: pd.DataFrame,
        min_length: int = 30,
        vehicle_classes: Optional[List[int]] = None
    ) -> Dict[int, np.ndarray]:
        """
        Extract individual vehicle trajectories from NGSIM data.
        
        Args:
            df: DataFrame with NGSIM data
            min_length: Minimum trajectory length (frames)
            vehicle_classes: Filter by vehicle class (1=motorcycle, 2=auto, 3=truck)
            
        Returns:
            Dictionary mapping vehicle_id to trajectory array (n_frames, 6)
            where columns are [x, y, vx, vy, ax, ay]
        """
        trajectories = {}
        
        # Filter by vehicle class if specified
        if vehicle_classes is not None:
            df = df[df['v_Class'].isin(vehicle_classes)]
        
        for vehicle_id in df['Vehicle_ID'].unique():
            # Get all frames for this vehicle
            vehicle_data = df[df['Vehicle_ID'] == vehicle_id].sort_values('Frame_ID')
            
            if len(vehicle_data) < min_length:
                continue
            
            # Check for temporal continuity (no missing frames)
            frame_ids = vehicle_data['Frame_ID'].values
            if not np.all(np.diff(frame_ids) == 1):
                warnings.warn(f"Vehicle {vehicle_id} has non-continuous frames, skipping...")
                continue
            
            # Extract positions (using Local_X, Local_Y for consistency)
            x = vehicle_data['Local_X'].values
            y = vehicle_data['Local_Y'].values
            
            # Velocity is provided in the data
            vx = np.zeros_like(x)
            # Approximate lateral velocity from position changes
            vx[1:] = np.diff(x) / self.dt
            vx[0] = vx[1]  # Replicate first value
            
            # Use longitudinal velocity from data
            vy = vehicle_data['v_Vel'].values
            
            # Acceleration is provided in the data
            ay = vehicle_data['v_Acc'].values
            
            # Approximate lateral acceleration
            ax = np.zeros_like(x)
            ax[1:] = np.diff(vx) / self.dt
            ax[0] = ax[1]
            
            # Combine into trajectory array: [x, y, vx, vy, ax, ay]
            trajectory = np.column_stack([x, y, vx, vy, ax, ay])
            
            trajectories[vehicle_id] = trajectory
        
        return trajectories
    
    def prepare_for_training(
        self,
        trajectories: Dict[int, np.ndarray],
        obs_len: int = 30,
        pred_len: int = 50,
        stride: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Prepare trajectories for training with observation/prediction split.
        
        Args:
            trajectories: Dictionary of vehicle trajectories
            obs_len: Number of observed frames (3.0 seconds at 10 Hz)
            pred_len: Number of frames to predict (5.0 seconds at 10 Hz)
            stride: Stride for sliding window
            
        Returns:
            X: Observation sequences (n_samples, obs_len, 6)
            y: Ground truth predictions (n_samples, pred_len, 2)
            vehicle_ids: List of vehicle IDs for each sample
        """
        X, y, vehicle_ids = [], [], []
        
        total_len = obs_len + pred_len
        
        for vehicle_id, traj in trajectories.items():
            n_frames = len(traj)
            
            if n_frames < total_len:
                continue
            
            # Create sliding windows with stride
            for i in range(0, n_frames - total_len + 1, stride):
                # Observation sequence (all features)
                obs = traj[i:i + obs_len]
                
                # Prediction ground truth (positions only)
                pred = traj[i + obs_len:i + total_len, :2]  # Only x, y
                
                X.append(obs)
                y.append(pred)
                vehicle_ids.append(vehicle_id)
        
        return np.array(X), np.array(y), vehicle_ids
    
    def get_lane_change_trajectories(
        self,
        df: pd.DataFrame,
        min_length: int = 50
    ) -> Dict[int, np.ndarray]:
        """
        Extract trajectories that involve lane changes.
        
        Args:
            df: DataFrame with NGSIM data
            min_length: Minimum trajectory length
            
        Returns:
            Dictionary of trajectories with lane changes
        """
        lane_change_trajectories = {}
        
        for vehicle_id in df['Vehicle_ID'].unique():
            vehicle_data = df[df['Vehicle_ID'] == vehicle_id].sort_values('Frame_ID')
            
            if len(vehicle_data) < min_length:
                continue
            
            # Check if lane changes occurred
            lanes = vehicle_data['Lane_ID'].values
            if len(np.unique(lanes)) > 1:
                # Extract trajectory
                trajectories = self.extract_trajectories(
                    vehicle_data.to_frame().T,
                    min_length=min_length
                )
                if vehicle_id in trajectories:
                    lane_change_trajectories[vehicle_id] = trajectories[vehicle_id]
        
        return lane_change_trajectories
    
    def get_dataset_statistics(
        self,
        df: pd.DataFrame
    ) -> Dict:
        """
        Compute dataset statistics.
        
        Args:
            df: DataFrame with NGSIM data
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_vehicles': df['Vehicle_ID'].nunique(),
            'total_frames': len(df),
            'duration_seconds': df['Frame_ID'].max() * self.dt,
            'avg_trajectory_length': df.groupby('Vehicle_ID').size().mean(),
            'position_x_range': (df['Local_X'].min(), df['Local_X'].max()),
            'position_y_range': (df['Local_Y'].min(), df['Local_Y'].max()),
            'velocity_mean': df['v_Vel'].mean(),
            'velocity_std': df['v_Vel'].std(),
            'velocity_range': (df['v_Vel'].min(), df['v_Vel'].max()),
            'acceleration_mean': df['v_Acc'].mean(),
            'acceleration_std': df['v_Acc'].std(),
            'vehicle_classes': df['v_Class'].value_counts().to_dict(),
            'lanes': df['Lane_ID'].value_counts().to_dict(),
        }
        
        return stats
    
    def split_train_val_test(
        self,
        X: np.ndarray,
        y: np.ndarray,
        vehicle_ids: List[int],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        by_vehicle: bool = True
    ) -> Tuple:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Input sequences
            y: Target sequences
            vehicle_ids: Vehicle IDs for each sample
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            by_vehicle: Split by unique vehicles (avoid data leakage)
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        
        if by_vehicle:
            # Split by unique vehicles to avoid data leakage
            unique_vehicles = np.unique(vehicle_ids)
            np.random.shuffle(unique_vehicles)
            
            n_vehicles = len(unique_vehicles)
            n_train = int(n_vehicles * train_ratio)
            n_val = int(n_vehicles * val_ratio)
            
            train_vehicles = set(unique_vehicles[:n_train])
            val_vehicles = set(unique_vehicles[n_train:n_train + n_val])
            test_vehicles = set(unique_vehicles[n_train + n_val:])
            
            # Get indices for each split
            train_idx = [i for i, v_id in enumerate(vehicle_ids) if v_id in train_vehicles]
            val_idx = [i for i, v_id in enumerate(vehicle_ids) if v_id in val_vehicles]
            test_idx = [i for i, v_id in enumerate(vehicle_ids) if v_id in test_vehicles]
        else:
            # Random split (may cause data leakage)
            n_samples = len(X)
            indices = np.random.permutation(n_samples)
            
            n_train = int(n_samples * train_ratio)
            n_val = int(n_samples * val_ratio)
            
            train_idx = indices[:n_train]
            val_idx = indices[n_train:n_train + n_val]
            test_idx = indices[n_train + n_val:]
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        return X_train, X_val, X_test, y_train, y_val, y_test


def load_ngsim_us101(
    data_path: str = './data/trajectories-0750am-0805am.txt',
    min_length: int = 30,
    obs_len: int = 30,
    pred_len: int = 50,
    vehicle_classes: Optional[List[int]] = None
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Convenience function to load and prepare NGSIM US 101 dataset.
    
    Args:
        data_path: Path to NGSIM data file
        min_length: Minimum trajectory length
        obs_len: Observation length (default: 3.0 seconds)
        pred_len: Prediction length (default: 5.0 seconds)
        vehicle_classes: Filter by vehicle class
        
    Returns:
        X: Observation sequences
        y: Prediction targets
        vehicle_ids: Vehicle IDs for each sample
    """
    loader = NGSIMLoader(data_path)
    
    # Load data
    df = loader.load_data(use_meters=True)
    
    # Print statistics
    stats = loader.get_dataset_statistics(df)
    print("\nNGSIM US 101 Dataset Statistics:")
    print(f"  Total vehicles: {stats['total_vehicles']}")
    print(f"  Total frames: {stats['total_frames']}")
    print(f"  Duration: {stats['duration_seconds']:.1f} seconds")
    print(f"  Avg trajectory length: {stats['avg_trajectory_length']:.1f} frames")
    print(f"  Velocity: {stats['velocity_mean']:.2f} ± {stats['velocity_std']:.2f} m/s")
    print(f"  Vehicle classes: {stats['vehicle_classes']}")
    
    # Extract trajectories
    trajectories = loader.extract_trajectories(
        df,
        min_length=min_length,
        vehicle_classes=vehicle_classes
    )
    print(f"\nExtracted {len(trajectories)} valid trajectories")
    
    # Prepare for training
    X, y, vehicle_ids = loader.prepare_for_training(
        trajectories,
        obs_len=obs_len,
        pred_len=pred_len
    )
    
    print(f"\nPrepared dataset:")
    print(f"  Observations (X): {X.shape}")
    print(f"  Predictions (y): {y.shape}")
    print(f"  Unique vehicles: {len(set(vehicle_ids))}")
    
    return X, y, vehicle_ids


if __name__ == "__main__":
    # Example usage
    print("NGSIM US 101 Dataset Loader Example\n")
    
    # Load and prepare dataset
    X, y, vehicle_ids = load_ngsim_us101()
    
    print(f"\nSample observation shape: {X[0].shape}")
    print(f"Sample prediction shape: {y[0].shape}")
