"""
Plot Training Curves from TensorBoard Logs
Generates visualization of training metrics
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import os
import sys

try:
    from tensorboard.backend.event_processing import event_accumulator
    TENSORBOARD_AVAILABLE = True
except ImportError:
    print("Warning: TensorBoard not installed. Install with: pip install tensorboard")
    TENSORBOARD_AVAILABLE = False


def find_tensorboard_logs(log_dir='logs/training'):
    """Find TensorBoard event files"""
    log_path = Path(log_dir)

    if not log_path.exists():
        print(f"Error: Log directory not found: {log_dir}")
        return None

    event_files = list(log_path.glob('events.out.tfevents.*'))

    if not event_files:
        print(f"Error: No TensorBoard event files found in {log_dir}")
        return None

    latest_file = max(event_files, key=lambda f: f.stat().st_mtime)
    print(f"Found TensorBoard log: {latest_file}")

    return str(log_path)


def load_tensorboard_data(log_dir):
    """Load data from TensorBoard logs"""
    if not TENSORBOARD_AVAILABLE:
        print("TensorBoard not available!")
        return None

    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()

    available_tags = ea.Tags()
    print(f"\nAvailable scalar tags: {available_tags.get('scalars', [])}")

    data = {}

    metrics = {
        'train_loss': 'train/epoch_loss',
        'train_acc': 'train/epoch_acc',
        'val_loss': 'val/loss',
        'val_acc': 'val/accuracy',
        'val_f1': 'val/f1_score',
        'val_precision': 'val/precision',
        'val_recall': 'val/recall',
        'learning_rate': 'learning_rate'
    }

    for key, tag in metrics.items():
        try:
            data[key] = [(s.step, s.value) for s in ea.Scalars(tag)]
        except KeyError:
            print(f"Warning: Metric '{tag}' not found in logs")
            data[key] = []

    return data


def plot_training_curves(data, output_path='results/plots/training_curves.png'):
    """Plot training curves"""

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training Metrics', fontsize=16, fontweight='bold')

    if data['train_loss'] and data['val_loss']:
        ax = axes[0, 0]
        train_epochs = [x[0] for x in data['train_loss']]
        train_losses = [x[1] for x in data['train_loss']]
        val_epochs = [x[0] for x in data['val_loss']]
        val_losses = [x[1] for x in data['val_loss']]

        ax.plot(train_epochs, train_losses, label='Train', linewidth=2, color='#3498db')
        ax.plot(val_epochs, val_losses, label='Validation', linewidth=2, color='#e74c3c')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    if data['train_acc'] and data['val_acc']:
        ax = axes[0, 1]
        train_epochs = [x[0] for x in data['train_acc']]
        train_accs = [x[1] * 100 for x in data['train_acc']]
        val_epochs = [x[0] for x in data['val_acc']]
        val_accs = [x[1] * 100 for x in data['val_acc']]

        ax.plot(train_epochs, train_accs, label='Train', linewidth=2, color='#3498db')
        ax.plot(val_epochs, val_accs, label='Validation', linewidth=2, color='#e74c3c')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    if data['val_f1']:
        ax = axes[0, 2]
        epochs = [x[0] for x in data['val_f1']]
        f1_scores = [x[1] for x in data['val_f1']]

        ax.plot(epochs, f1_scores, linewidth=2, color='#2ecc71')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('F1 Score', fontsize=12)
        ax.set_title('Validation F1 Score', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        best_f1 = max(f1_scores)
        best_epoch = epochs[f1_scores.index(best_f1)]
        ax.axhline(y=best_f1, color='r', linestyle='--', alpha=0.5)
        ax.text(best_epoch, best_f1, f'Best: {best_f1:.4f}',
                fontsize=10, color='red', fontweight='bold')

    if data['val_precision'] and data['val_recall']:
        ax = axes[1, 0]
        prec_epochs = [x[0] for x in data['val_precision']]
        precisions = [x[1] for x in data['val_precision']]
        rec_epochs = [x[0] for x in data['val_recall']]
        recalls = [x[1] for x in data['val_recall']]

        ax.plot(prec_epochs, precisions, label='Precision', linewidth=2, color='#9b59b6')
        ax.plot(rec_epochs, recalls, label='Recall', linewidth=2, color='#e67e22')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Precision & Recall', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    if data['learning_rate']:
        ax = axes[1, 1]
        epochs = [x[0] for x in data['learning_rate']]
        lrs = [x[1] for x in data['learning_rate']]

        ax.plot(epochs, lrs, linewidth=2, color='#34495e')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Learning Rate', fontsize=12)
        ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.axis('off')

    if data['val_acc'] and data['val_f1']:
        final_val_acc = data['val_acc'][-1][1] * 100 if data['val_acc'] else 0
        best_val_acc = max([x[1] for x in data['val_acc']]) * 100 if data['val_acc'] else 0
        final_f1 = data['val_f1'][-1][1] if data['val_f1'] else 0
        best_f1 = max([x[1] for x in data['val_f1']]) if data['val_f1'] else 0
        total_epochs = len(data['val_acc']) if data['val_acc'] else 0

        summary_text = f"""
        TRAINING SUMMARY
        ═══════════════════════════

        Total Epochs: {total_epochs}

        Final Metrics:
          • Val Accuracy: {final_val_acc:.2f}%
          • Val F1 Score: {final_f1:.4f}

        Best Metrics:
          • Best Val Accuracy: {best_val_acc:.2f}%
          • Best Val F1 Score: {best_f1:.4f}
        """

        ax.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round',
                facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Training curves saved to: {output_path}")

    plt.close()


def plot_from_checkpoint(checkpoint_path='models/checkpoints/best_model.pth'):
    """Plot basic metrics from checkpoint file (fallback)"""
    import torch

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    metrics = checkpoint.get('metrics', {})
    epoch = checkpoint.get('epoch', 0)

    print("\n" + "="*80)
    print("CHECKPOINT METRICS")
    print("="*80)
    print(f"\nEpoch: {epoch + 1}")
    print(f"Validation Loss: {metrics.get('loss', 0):.4f}")
    print(f"Validation Accuracy: {metrics.get('accuracy', 0):.4f}")
    print(f"Validation F1 Score: {metrics.get('f1_score', 0):.4f}")
    print(f"Validation Precision: {metrics.get('precision', 0):.4f}")
    print(f"Validation Recall: {metrics.get('recall', 0):.4f}")
    print("="*80)


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description='Plot training curves')
    parser.add_argument(
        '--log-dir',
        type=str,
        default='logs/training',
        help='TensorBoard log directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/plots/training_curves.png',
        help='Output path for plot'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='models/checkpoints/best_model.pth',
        help='Checkpoint path (fallback)'
    )

    args = parser.parse_args()

    print("="*80)
    print("TRAINING CURVE PLOTTER")
    print("="*80)

    log_dir = find_tensorboard_logs(args.log_dir)

    if log_dir and TENSORBOARD_AVAILABLE:
        print("\nLoading TensorBoard data...")
        data = load_tensorboard_data(log_dir)

        if data:
            print("\nGenerating plots...")
            plot_training_curves(data, args.output)
            print("\n✓ Plots generated successfully!")
        else:
            print("\nFailed to load TensorBoard data")
            print("Trying checkpoint fallback...")
            plot_from_checkpoint(args.checkpoint)
    else:
        print("\nTensorBoard logs not available")
        print("Showing metrics from checkpoint...")
        plot_from_checkpoint(args.checkpoint)


if __name__ == "__main__":
    main()