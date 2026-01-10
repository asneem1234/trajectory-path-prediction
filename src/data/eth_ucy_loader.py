"""
ETH/UCY Pedestrian Trajectory Dataset Loader

This module provides utilities for loading and processing the ETH/UCY dataset,
a standard benchmark for trajectory prediction research.

Dataset Information:
- 5 scenes: ETH, Hotel, Univ, Zara1, Zara2
- Pedestrian trajectories in real-world environments
- Format: frame_id, pedestrian_id, x, y (position in meters)
- Sampling rate: 2.5 fps (every 0.4 seconds)

Download: https://github.com/StanfordASL/Trajectron-plus-plus/tree/master/experiments/pedestrians/raw
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import urllib.request
import os


class ETHUCYLoader:
    """
    Load and preprocess ETH/UCY pedestrian trajectory dataset.
    """
    
    # Dataset download URLs (from Trajectron++ repository)
    DATASET_URLS = {
        'eth': 'https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/experiments/pedestrians/raw/raw/biwi/biwi_eth.txt',
        'hotel': 'https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/experiments/pedestrians/raw/raw/biwi/biwi_hotel.txt',
        'univ': 'https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/experiments/pedestrians/raw/raw/students03/students03.txt',
        'zara1': 'https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/experiments/pedestrians/raw/raw/crowds/crowds_zara01.txt',
        'zara2': 'https://raw.githubusercontent.com/StanfordASL/Trajectron-plus-plus/master/experiments/pedestrians/raw/raw/crowds/crowds_zara02.txt',
    }
    
    def __init__(self, data_dir: str = './data/eth_ucy'):
        """
        Initialize ETH/UCY dataset loader.
        
        Args:
            data_dir: Directory to store/load dataset files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.dt = 0.4  # Time step (seconds) - 2.5 fps
        
    def download_dataset(self, scenes: Optional[List[str]] = None):
        """
        Download ETH/UCY dataset files.
        
        Args:
            scenes: List of scene names to download. If None, download all.
        """
        if scenes is None:
            scenes = list(self.DATASET_URLS.keys())
        
        print(f"Downloading ETH/UCY dataset to {self.data_dir}")
        
        for scene in scenes:
            if scene not in self.DATASET_URLS:
                print(f"Warning: Unknown scene '{scene}', skipping...")
                continue
            
            file_path = self.data_dir / f"{scene}.txt"
            
            if file_path.exists():
                print(f"  {scene}.txt already exists, skipping...")
                continue
            
            try:
                print(f"  Downloading {scene}.txt...")
                urllib.request.urlretrieve(
                    self.DATASET_URLS[scene],
                    file_path
                )
                print(f"  ✓ {scene}.txt downloaded successfully")
            except Exception as e:
                print(f"  ✗ Error downloading {scene}.txt: {e}")
        
        print("Download complete!")
    
    def load_scene(self, scene_name: str) -> pd.DataFrame:
        """
        Load a single scene from ETH/UCY dataset.
        
        Args:
            scene_name: Name of scene (eth, hotel, univ, zara1, zara2)
            
        Returns:
            DataFrame with columns: frame, pedestrian_id, x, y
        """
        file_path = self.data_dir / f"{scene_name}.txt"
        
        if not file_path.exists():
            raise FileNotFoundError(
                f"Scene file not found: {file_path}\n"
                f"Run download_dataset() first to download the data."
            )
        
        # ETH/UCY format: frame_id pedestrian_id x y
        df = pd.read_csv(
            file_path,
            sep='\t',
            header=None,
            names=['frame', 'pedestrian_id', 'x', 'y']
        )
        
        # Convert to float
        df = df.astype({'frame': int, 'pedestrian_id': int, 'x': float, 'y': float})
        
        return df
    
    def extract_trajectories(
        self,
        df: pd.DataFrame,
        min_length: int = 20
    ) -> Dict[int, np.ndarray]:
        """
        Extract individual pedestrian trajectories from scene data.
        
        Args:
            df: DataFrame with scene data
            min_length: Minimum trajectory length to keep
            
        Returns:
            Dictionary mapping pedestrian_id to trajectory array (n_frames, 4)
            where columns are [x, y, vx, vy]
        """
        trajectories = {}
        
        for ped_id in df['pedestrian_id'].unique():
            # Get all frames for this pedestrian
            ped_data = df[df['pedestrian_id'] == ped_id].sort_values('frame')
            
            if len(ped_data) < min_length:
                continue
            
            # Extract positions
            positions = ped_data[['x', 'y']].values
            
            # Compute velocities (finite differences)
            velocities = np.gradient(positions, axis=0) / self.dt
            
            # Combine positions and velocities
            trajectory = np.hstack([positions, velocities])
            
            trajectories[ped_id] = trajectory
        
        return trajectories
    
    def load_all_scenes(
        self,
        scenes: Optional[List[str]] = None,
        min_length: int = 20
    ) -> Tuple[List[np.ndarray], List[str]]:
        """
        Load trajectories from multiple scenes.
        
        Args:
            scenes: List of scene names. If None, load all available scenes.
            min_length: Minimum trajectory length
            
        Returns:
            trajectories: List of trajectory arrays
            scene_labels: List of scene names for each trajectory
        """
        if scenes is None:
            scenes = ['eth', 'hotel', 'univ', 'zara1', 'zara2']
        
        all_trajectories = []
        scene_labels = []
        
        for scene_name in scenes:
            try:
                print(f"Loading scene: {scene_name}")
                df = self.load_scene(scene_name)
                trajectories = self.extract_trajectories(df, min_length)
                
                print(f"  Found {len(trajectories)} trajectories")
                
                for ped_id, traj in trajectories.items():
                    all_trajectories.append(traj)
                    scene_labels.append(scene_name)
                    
            except FileNotFoundError as e:
                print(f"  Skipping {scene_name}: {e}")
                continue
        
        print(f"\nTotal trajectories loaded: {len(all_trajectories)}")
        
        return all_trajectories, scene_labels
    
    def prepare_for_training(
        self,
        trajectories: List[np.ndarray],
        obs_len: int = 8,
        pred_len: int = 12
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare trajectories for training with observation/prediction split.
        
        Standard ETH/UCY benchmark uses:
        - obs_len = 8 frames (3.2 seconds)
        - pred_len = 12 frames (4.8 seconds)
        
        Args:
            trajectories: List of trajectory arrays
            obs_len: Number of observed frames
            pred_len: Number of frames to predict
            
        Returns:
            X: Observation sequences (n_samples, obs_len, 4)
            y: Ground truth predictions (n_samples, pred_len, 2)
        """
        X, y = [], []
        
        for traj in trajectories:
            n_frames = len(traj)
            total_len = obs_len + pred_len
            
            # Create sliding windows
            for i in range(n_frames - total_len + 1):
                # Observation sequence (with velocities)
                obs = traj[i:i + obs_len]
                
                # Prediction ground truth (positions only)
                pred = traj[i + obs_len:i + total_len, :2]  # Only x, y
                
                X.append(obs)
                y.append(pred)
        
        return np.array(X), np.array(y)
    
    def get_dataset_statistics(self, trajectories: List[np.ndarray]) -> Dict:
        """
        Compute dataset statistics.
        
        Args:
            trajectories: List of trajectory arrays
            
        Returns:
            Dictionary with statistics
        """
        all_positions = np.vstack([traj[:, :2] for traj in trajectories])
        all_velocities = np.vstack([traj[:, 2:] for traj in trajectories])
        
        stats = {
            'num_trajectories': len(trajectories),
            'total_frames': sum(len(traj) for traj in trajectories),
            'avg_trajectory_length': np.mean([len(traj) for traj in trajectories]),
            'position_mean': all_positions.mean(axis=0),
            'position_std': all_positions.std(axis=0),
            'velocity_mean': all_velocities.mean(axis=0),
            'velocity_std': all_velocities.std(axis=0),
            'min_trajectory_length': min(len(traj) for traj in trajectories),
            'max_trajectory_length': max(len(traj) for traj in trajectories),
        }
        
        return stats


def download_and_prepare_eth_ucy(
    data_dir: str = './data/eth_ucy',
    scenes: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to download and prepare ETH/UCY dataset.
    
    Args:
        data_dir: Directory to store dataset
        scenes: List of scenes to load
        
    Returns:
        X: Observation sequences
        y: Prediction targets
    """
    loader = ETHUCYLoader(data_dir)
    
    # Download if needed
    loader.download_dataset(scenes)
    
    # Load all trajectories
    trajectories, scene_labels = loader.load_all_scenes(scenes)
    
    # Prepare for training
    X, y = loader.prepare_for_training(trajectories)
    
    # Print statistics
    stats = loader.get_dataset_statistics(trajectories)
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    return X, y


if __name__ == "__main__":
    # Example usage
    print("ETH/UCY Dataset Loader Example\n")
    
    # Download and prepare dataset
    X, y = download_and_prepare_eth_ucy()
    
    print(f"\nPrepared dataset:")
    print(f"  Observations (X): {X.shape}")
    print(f"  Predictions (y): {y.shape}")
