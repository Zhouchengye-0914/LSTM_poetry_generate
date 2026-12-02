from pathlib import Path

import numpy as np
import torch


def set_seed(seed=42):
    """设置随机种子保证可复现性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def plot_metrics(loss_values, perplexity_values, val_loss_values=None, save_path="assets/training_metrics.png"):
    """绘制训练指标曲线"""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plt.plot(loss_values, label='Training Loss', alpha=0.7, linewidth=0.5)
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(perplexity_values, label='Perplexity', color='orange', linewidth=0.5)
    plt.xlabel('Batch')
    plt.ylabel('Perplexity')
    plt.title('Training Perplexity')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if val_loss_values:
        plt.subplot(1, 3, 3)
        epochs = range(1, len(val_loss_values) + 1)
        plt.plot(epochs, val_loss_values, label='Validation Loss', color='red', marker='o', markersize=3)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'✓ 训练曲线已保存至 {save_path}')
