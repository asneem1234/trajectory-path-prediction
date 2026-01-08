"""
Visualization utilities for trajectory prediction.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List
import seaborn as sns


def plot_trajectory(
    trajectory: np.ndarray,
    predictions: Optional[np.ndarray] = None,
    ground_truth: Optional[np.ndarray] = None,
    title: str = "Vehicle Trajectory",
    save_path: Optional[str] = None
):
    """
    Plot trajectory with optional predictions.
    
    Args:
        trajectory: Historical trajectory (n_points, 2)
        predictions: Predicted future trajectory (n_points, 2)
        ground_truth: Ground truth future trajectory (n_points, 2)
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 8))
    
    # Plot historical trajectory
    plt.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        'b-',
        linewidth=2,
        label='Historical',
        marker='o',
        markersize=4
    )
    
    # Plot predictions
    if predictions is not None:
        plt.plot(
            predictions[:, 0],
            predictions[:, 1],
            'r--',
            linewidth=2,
            label='Prediction',
            marker='s',
            markersize=4
        )
    
    # Plot ground truth
    if ground_truth is not None:
        plt.plot(
            ground_truth[:, 0],
            ground_truth[:, 1],
            'g-',
            linewidth=2,
            label='Ground Truth',
            marker='^',
            markersize=4
        )
    
    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_training_history(
    history: dict,
    save_path: Optional[str] = None
):
    """
    Plot training history (loss and metrics).
    
    Args:
        history: Dictionary with training history
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history:
        axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot ADE
    if 'train_ade' in history:
        axes[1].plot(history['train_ade'], label='Train ADE', linewidth=2)
    if 'val_ade' in history:
        axes[1].plot(history['val_ade'], label='Validation ADE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('ADE (m)', fontsize=12)
    axes[1].set_title('Average Displacement Error', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_multiple_predictions(
    trajectories_list: List[np.ndarray],
    predictions_list: List[np.ndarray],
    labels: List[str],
    title: str = "Trajectory Predictions Comparison",
    save_path: Optional[str] = None
):
    """
    Plot multiple trajectory predictions for comparison.
    
    Args:
        trajectories_list: List of historical trajectories
        predictions_list: List of predictions
        labels: Labels for each prediction
        title: Plot title
        save_path: Path to save figure
    """
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.rainbow(np.linspace(0, 1, len(predictions_list)))
    
    # Plot historical (only once)
    if len(trajectories_list) > 0:
        plt.plot(
            trajectories_list[0][:, 0],
            trajectories_list[0][:, 1],
            'k-',
            linewidth=3,
            label='Historical',
            marker='o',
            markersize=5
        )
    
    # Plot all predictions
    for i, (pred, label) in enumerate(zip(predictions_list, labels)):
        plt.plot(
            pred[:, 0],
            pred[:, 1],
            '--',
            color=colors[i],
            linewidth=2,
            label=label,
            marker='s',
            markersize=4
        )
    
    plt.xlabel('X Position (m)', fontsize=12)
    plt.ylabel('Y Position (m)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_error_distribution(
    errors: np.ndarray,
    metric_name: str = "ADE",
    save_path: Optional[str] = None
):
    """
    Plot error distribution.
    
    Args:
        errors: Array of errors
        metric_name: Name of the metric
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))
    
    plt.hist(errors, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.axvline(np.mean(errors), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(errors):.3f}')
    plt.axvline(np.median(errors), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(errors):.3f}')
    
    plt.xlabel(f'{metric_name} (m)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'{metric_name} Distribution', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_quantum_circuit_depth(
    circuit_depths: List[int],
    labels: List[str],
    save_path: Optional[str] = None
):
    """
    Plot quantum circuit depth comparison.
    
    Args:
        circuit_depths: List of circuit depths
        labels: Circuit labels
        save_path: Path to save figure
    """
    plt.figure(figsize=(10, 6))
    
    bars = plt.bar(labels, circuit_depths, color='skyblue', edgecolor='black', alpha=0.7)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{int(height)}',
            ha='center',
            va='bottom',
            fontsize=10
        )
    
    plt.xlabel('Circuit Type', fontsize=12)
    plt.ylabel('Circuit Depth', fontsize=12)
    plt.title('Quantum Circuit Depth Comparison', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
