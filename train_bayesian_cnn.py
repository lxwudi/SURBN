from __future__ import annotations
import argparse
import json
import os
# UTF-8 console encoding fix on Windows
import sys
if os.name == "nt":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch
import torch.nn as nn
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

# 仅使用标准的 BayesianCNN 模型与预测辅助函数
from bayesian_cnn import (
    BayesianCNN,
    monte_carlo_predict_with_confidence,
)
from data_loader import DataProcessor
from reliability_metrics import (
    compute_reliability_summary,
    plot_reliability_diagram,
    plot_risk_coverage_curve,
    write_prediction_table,
)
from calibration import calibrate_folds


def _fit_fold_pca(
    file_paths,
    train_idx,
    whisper_cache_root: str,
    data_root: str = "data",
    n_components: int = 128,
):
    """在当前折的训练集上 fit PCA，防止跨折数据泄露。
    返回已 fit 的 PCA 对象；若可用样本数不足则返回 None。
    """
    X = []
    for i in train_idx:
        audio_path = str(file_paths[i])
        try:
            rel = os.path.relpath(audio_path, start=data_root)
        except Exception:
            rel = os.path.basename(audio_path)
        npy_path = os.path.join(whisper_cache_root, os.path.splitext(rel)[0] + ".npy")
        if not os.path.exists(npy_path):
            continue
        try:
            vec = np.load(npy_path).reshape(-1)
            X.append(vec)
        except Exception:
            continue
    if len(X) < n_components:
        return None
    X_mat = np.stack(X, axis=0)
    pca = PCA(n_components=n_components, whiten=False).fit(X_mat)
    return pca


def precompute_raw_whisper_features(processor: DataProcessor, file_paths) -> None:
    """Populate frozen embeddings before fitting any training-fold PCA."""
    processor.whisper_pca_map.clear()
    processor.whisper_feature_cache.clear()
    for path in file_paths:
        if processor.extract_whisper_features(str(path)) is None:
            raise RuntimeError(f"Whisper feature extraction failed: {path}")
    processor.whisper_feature_cache.clear()
    processor.whisper_extractor = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_fold_whisper_preprocess_artifacts(
    fold_run_root: Path,
    dataset_key: str,
    pca_obj: PCA | None,
    train_sample_count: int,
    whisper_cache_root: str | None,
) -> dict[str, object]:
    """Persist the exact fold-level Whisper preprocessing state for safe later evaluation."""
    info: dict[str, object] = {
        "version": 1,
        "dataset_key": str(dataset_key),
        "train_sample_count": int(train_sample_count),
        "whisper_cache_root": str(whisper_cache_root) if whisper_cache_root else None,
        "mode": "raw",
        "pca_path": None,
        "n_components": None,
        "n_features_in": None,
    }

    if pca_obj is not None:
        pca_path = fold_run_root / "whisper_pca_128.joblib"
        joblib.dump(pca_obj, pca_path)
        info.update(
            {
                "mode": "pca",
                "pca_path": str(pca_path.as_posix()),
                "n_components": int(getattr(pca_obj, "n_components_", 0)),
                "n_features_in": int(getattr(pca_obj, "n_features_in_", 0)),
            }
        )

    meta_path = fold_run_root / "whisper_preprocess.json"
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)

    return info


def _infer_whisper_feature_dim_without_pca(
    processor: DataProcessor,
    dataset_key: str | None = None,
) -> int:
    """Infer the runtime Whisper feature dimension without relying on global PCA."""
    cache_roots: list[str] = []
    if processor.whisper_cache_root:
        if dataset_key:
            dataset_root = os.path.join(processor.whisper_cache_root, dataset_key)
            if os.path.isdir(dataset_root):
                cache_roots.append(dataset_root)
        cache_roots.append(processor.whisper_cache_root)

    seen_roots: set[str] = set()
    for root in cache_roots:
        norm_root = os.path.normpath(root)
        if norm_root in seen_roots or not os.path.isdir(root):
            continue
        seen_roots.add(norm_root)
        for walk_root, _, files in os.walk(root):
            for fn in files:
                if not fn.lower().endswith(".npy"):
                    continue
                try:
                    arr = np.load(os.path.join(walk_root, fn))
                    return int(np.asarray(arr).reshape(-1).shape[0])
                except Exception:
                    continue

    base_dim = 1280 if "large" in str(processor.whisper_model_name).lower() else 768
    if str(processor.whisper_pooling).lower() == "mean_std":
        return int(base_dim * 2)
    return int(base_dim)


def _snapshot_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Create an immutable CPU copy of the current model weights."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_experiment_seeds(
    seed: int,
    split_seed: int | None,
    train_seed: int | None,
) -> tuple[int, int]:
    """Resolve new independent seeds while preserving legacy --seed behavior."""
    legacy_seed = int(seed)
    return (
        legacy_seed if split_seed is None else int(split_seed),
        legacy_seed if train_seed is None else int(train_seed),
    )


def make_stratified_cv_splits(
    labels,
    *,
    n_splits: int,
    split_seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    labels_array = np.asarray(labels)
    splitter = StratifiedKFold(
        n_splits=int(n_splits),
        shuffle=True,
        random_state=int(split_seed),
    )
    return list(splitter.split(np.zeros(len(labels_array)), labels_array))


def mixup_data(inputs: torch.Tensor, targets: torch.Tensor, alpha: float = 0.4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0.0:
        return inputs, targets, targets, 1.0
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(inputs.size(0), device=inputs.device)
    mixed_inputs = lam * inputs + (1 - lam) * inputs[index, :]
    targets_a = targets
    targets_b = targets[index]
    return mixed_inputs, targets_a, targets_b, lam


class CenterLoss(nn.Module):
    """中心损失：拉近同类样本特征到各自中心，降低类内方差。"""
    def __init__(self, num_classes: int, feat_dim: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_centers = self.centers.index_select(0, labels)
        loss = ((features - batch_centers) ** 2).sum(dim=1).mean()
        return loss


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    max_grad_norm: float = 1.0,
    mixup_alpha: float = 0.0,
    center_criterion: nn.Module | None = None,
    center_optimizer: torch.optim.Optimizer | None = None,
    center_weight: float = 0.0,
    kl_beta: float | None = None,
    dataset_size: int | None = None,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        # 支持 inputs 为 (spec_tensor, global_whisper_tensor) 的情况
        if isinstance(inputs, (list, tuple)):
            inputs_tensor = inputs[0].to(device)
            global_feat = inputs[1].to(device)
        else:
            inputs_tensor = inputs.to(device)
            global_feat = None

        targets = targets.to(device)

        optimizer.zero_grad()
        if mixup_alpha > 0.0:
            # 若同时存在全局特征，需同时对其进行 mixup
            if global_feat is not None:
                # 手动实现 mixup，以便同时混合 inputs 和全局特征
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                index = torch.randperm(inputs_tensor.size(0), device=inputs_tensor.device)
                mixed_inputs = lam * inputs_tensor + (1 - lam) * inputs_tensor[index, :]
                targets_a = targets
                targets_b = targets[index]
                mixed_global = lam * global_feat + (1 - lam) * global_feat[index, :]
                logits = model(mixed_inputs, mixed_global)
                loss = lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)
                preds = logits.argmax(dim=1)
                correct += (lam * (preds == targets_a).float() + (1 - lam) * (preds == targets_b).float()).sum().item()
            else:
                inputs_mixed, targets_a, targets_b, lam = mixup_data(inputs_tensor, targets, mixup_alpha)
                logits = model(inputs_mixed)
                loss = lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)
                preds = logits.argmax(dim=1)
                correct += (lam * (preds == targets_a).float() + (1 - lam) * (preds == targets_b).float()).sum().item()
        else:
            logits = model(inputs_tensor, global_feat)
            loss = criterion(logits, targets)
            if center_criterion is not None and center_weight > 0.0:
                # 提取特征向量以计算中心损失（_forward_features 使用 CNN 输入）
                if hasattr(model, "_forward_features"):
                    features = model._forward_features(inputs_tensor)
                elif hasattr(model, "extract_features"):
                    features = model.extract_features(inputs_tensor)
                else:
                    features = None
                if features is not None:
                    c_loss = center_criterion(features, targets)
                    loss = loss + center_weight * c_loss
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()

        # 显式KL损失（如启用变分层）
        if kl_beta is not None and hasattr(model, "kl_divergence"):
            kl = model.kl_divergence()
            N = dataset_size if dataset_size is not None else len(loader.dataset)
            loss = loss + float(kl_beta) * kl / max(1, int(N))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        running_loss += loss.item() * inputs_tensor.size(0)
        total += targets.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def kl_annealing_weight(epoch: int, warmup_epochs: int, start: float, end: float) -> float:
    """Equation (10), with the first training epoch numbered one."""
    if warmup_epochs <= 0:
        return float(end)
    fraction = min(1.0, max(0.0, float(epoch) / warmup_epochs))
    return float(start + (end - start) * fraction)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    enable_mc_dropout: bool = False,
) -> Tuple[float, float]:
    model.eval()
    if hasattr(model, "set_mc_dropout"):
        model.set_mc_dropout(enable_mc_dropout)
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            # 支持 inputs 为 (spec_tensor, global_whisper_tensor)
            if isinstance(inputs, (list, tuple)):
                inputs_tensor = inputs[0].to(device)
                global_feat = inputs[1].to(device)
            else:
                inputs_tensor = inputs.to(device)
                global_feat = None

            targets = targets.to(device)
            logits = model(inputs_tensor, global_feat)
            loss = criterion(logits, targets)

            running_loss += loss.item() * inputs_tensor.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_training_curves(history: Dict[str, List[float]], save_path: Path) -> Path:
    epochs = range(1, len(history["train_loss"]) + 1)
    # 更宽更扁的横向画布比例，便于在屏幕上浏览
    fig = plt.figure(figsize=(16, 4), dpi=200)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    # 移除上方标题
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    # 移除上方标题
    ax2.legend()

    # 在底部添加每个子图的说明文字（基于保存文件名推断数据集）
    try:
        stem = Path(save_path).stem  # 例如 emodb_training_curves
        ds_tag = stem.split("_")[0].upper()
    except Exception:
        ds_tag = ""
    # 预留底部空间，并写入说明
    fig.subplots_adjust(bottom=0.2, wspace=0.25)
    if ds_tag:
        fig.text(0.25, 0.03, f"Loss Curve on {ds_tag} dataset", ha="center")
        fig.text(0.75, 0.03, f"Accuracy Curve on {ds_tag} dataset", ha="center")
    else:
        fig.text(0.5, 0.03, "Training Curves", ha="center")

    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Path,
    dataset_name: str | None = None,
) -> Path:
    """保存混淆矩阵图像（按行归一化百分比）：
    - 颜色与文本均显示每行占比（百分比），更直观比较类别间召回；
    - 右侧色条刻度以 0%–100% 显示，而非 0–1 小数。
    """
    # 按行归一化到百分比（行和为1），用于着色
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    # 防止除零：行和为0的行保持0
    norm = np.divide(cm, np.maximum(row_sums, 1e-9))

    fig, ax = plt.subplots(figsize=(10.5, 9.25))
    im = ax.imshow(norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    try:
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="4.5%", pad=0.12)
        cbar = ax.figure.colorbar(im, cax=cax)
    except Exception:
        cbar = ax.figure.colorbar(im, ax=ax)
    # 色条显示百分比刻度（0%–100%）
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    cbar.ax.tick_params(labelsize=16)
    try:
        cbar.set_ticks(np.linspace(0, 1, 6))
    except Exception:
        pass
    try:
        cbar.set_label("")
    except Exception:
        pass
    ax.set(xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)))
    display_names = []
    for name in class_names:
        key = str(name).strip()
        lower = key.lower()
        mapping = {
            "angry": "anger",
            "anger": "anger",
            "happy": "happiness",
            "happiness": "happiness",
            "sad": "sadness",
            "sadness": "sadness",
            "fearful": "fear",
            "fear": "fear",
            "surprised": "surprise",
            "surprise": "surprise",
            "disgusted": "disgust",
            "disgust": "disgust",
            "neutral": "neutral",
        }
        out = mapping.get(lower, key)
        if key[:1].isupper():
            out = out[:1].upper() + out[1:]
        display_names.append(out)
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=18)
    ax.set_yticklabels(display_names, fontsize=18)
    ax.set_ylabel("True label", fontsize=22)

    dataset_label = None
    if dataset_name:
        dataset_label = str(dataset_name).strip().upper()
    else:
        stem = save_path.stem
        suffix = "_confusion_matrix"
        if stem.endswith(suffix):
            dataset_label = stem[: -len(suffix)].upper()

    xlabel = "Predicted label"
    if dataset_label:
        xlabel = f"{xlabel} ({dataset_label})"
    ax.set_xlabel(xlabel, fontsize=22)

    # 阈值基于归一化矩阵的中位水平，以提升可读性
    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # 文本显示百分比（每行占比），与颜色一致
            ax.text(
                j,
                i,
                f"{norm[i, j]:.2%}",
                ha="center",
                va="center",
                fontsize=16,
                color="white" if norm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_confidence_intervals(confidence_results: Dict, emotion_mapping: Dict, save_path: Path) -> Path:
    """绘制置信区间和不确定性度量的可视化图表"""
    # 配置中文字体，避免中文乱码与负号显示问题
    import matplotlib as mpl
    mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    mpl.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 置信区间宽度分布
    ci_width = torch.tensor(confidence_results["mean_ci_width"]).numpy()
    axes[0, 0].hist(ci_width, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('置信区间宽度')
    axes[0, 0].set_ylabel('频数')
    axes[0, 0].set_title('置信区间宽度分布')
    axes[0, 0].axvline(ci_width.mean(), color='red', linestyle='--', 
                       label=f'均值：{ci_width.mean():.4f}')
    axes[0, 0].legend()
    
    # 2. 预测熵分布
    pred_entropy = torch.tensor(confidence_results["predictive_entropy"]).numpy()
    axes[0, 1].hist(pred_entropy, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].set_xlabel('预测熵')
    axes[0, 1].set_ylabel('频数')
    axes[0, 1].set_title('预测熵分布')
    axes[0, 1].axvline(pred_entropy.mean(), color='red', linestyle='--',
                       label=f'均值：{pred_entropy.mean():.4f}')
    axes[0, 1].legend()
    
    # 3. 互信息分布
    mutual_info = torch.tensor(confidence_results["mutual_information"]).numpy()
    axes[1, 0].hist(mutual_info, bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 0].set_xlabel('互信息')
    axes[1, 0].set_ylabel('频数')
    axes[1, 0].set_title('互信息分布')
    axes[1, 0].axvline(mutual_info.mean(), color='red', linestyle='--',
                       label=f'均值：{mutual_info.mean():.4f}')
    axes[1, 0].legend()
    
    # 4. 变异系数分布
    coeff_var = torch.tensor(confidence_results["coefficient_of_variation"]).numpy()
    axes[1, 1].hist(coeff_var, bins=30, alpha=0.7, color='pink', edgecolor='black')
    axes[1, 1].set_xlabel('变异系数')
    axes[1, 1].set_ylabel('频数')
    axes[1, 1].set_title('变异系数分布')
    axes[1, 1].axvline(coeff_var.mean(), color='red', linestyle='--',
                       label=f'均值：{coeff_var.mean():.4f}')
    axes[1, 1].legend()
    
    plt.tight_layout()
    try:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    except MemoryError:
        print(f"Warning: failed to save uncertainty-by-class plot due to MemoryError: {save_path}")
    finally:
        plt.close(fig)
    return save_path


def plot_uncertainty_by_class(confidence_results: Dict, targets: np.ndarray, 
                             emotion_mapping: Dict, save_path: Path) -> Path:
    """按类别绘制不确定性度量"""
    # 配置中文字体，避免中文乱码与负号显示问题
    import matplotlib as mpl
    mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    mpl.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    class_names = list(emotion_mapping.keys())
    n_classes = len(class_names)
    
    # 确保targets是numpy数组
    if not isinstance(targets, np.ndarray):
        targets = np.array(targets)
    
    # 准备数据
    ci_width = torch.tensor(confidence_results["mean_ci_width"]).numpy()
    pred_entropy = torch.tensor(confidence_results["predictive_entropy"]).numpy()
    mutual_info = torch.tensor(confidence_results["mutual_information"]).numpy()
    coeff_var = torch.tensor(confidence_results["coefficient_of_variation"]).numpy()
    
    # 按类别分组数据
    class_ci_width = [ci_width[targets == i] for i in range(n_classes)]
    class_pred_entropy = [pred_entropy[targets == i] for i in range(n_classes)]
    class_mutual_info = [mutual_info[targets == i] for i in range(n_classes)]
    class_coeff_var = [coeff_var[targets == i] for i in range(n_classes)]
    
    # 1. 置信区间宽度箱线图
    axes[0, 0].boxplot(class_ci_width)
    axes[0, 0].set_xticklabels(class_names)
    axes[0, 0].set_ylabel('置信区间宽度')
    axes[0, 0].set_title('不同情感类别的置信区间宽度')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. 预测熵箱线图
    axes[0, 1].boxplot(class_pred_entropy)
    axes[0, 1].set_xticklabels(class_names)
    axes[0, 1].set_ylabel('预测熵')
    axes[0, 1].set_title('不同情感类别的预测熵')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. 互信息箱线图
    axes[1, 0].boxplot(class_mutual_info)
    axes[1, 0].set_xticklabels(class_names)
    axes[1, 0].set_ylabel('互信息')
    axes[1, 0].set_title('不同情感类别的互信息')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. 变异系数箱线图
    axes[1, 1].boxplot(class_coeff_var)
    axes[1, 1].set_xticklabels(class_names)
    axes[1, 1].set_ylabel('变异系数')
    axes[1, 1].set_title('不同情感类别的变异系数')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return save_path


def main() -> None:
    # 预解析仅用于读取配置文件路径
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None, help="JSON 配置文件路径")
    pre_args, remaining = pre_parser.parse_known_args()

    # 主解析器
    parser = argparse.ArgumentParser(description="Train Bayesian CNN for Speech Emotion Recognition")
    parser.add_argument("--config", default=None, help="JSON 配置文件路径")
    parser.add_argument("--dataset", choices=["emodb", "savee", "iemocap", "casia"], required=True, help="数据集名称")
    parser.add_argument("--data-root", default="data", help="数据根目录")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--mc-samples", type=int, default=100, help="Monte Carlo Dropout采样次数")
    parser.add_argument("--seed", type=int, default=42, help="Legacy seed used for both splitting and training unless the independent seeds are set")
    parser.add_argument("--split-seed", type=int, default=None, help="Seed used only to construct cross-validation folds")
    parser.add_argument("--train-seed", type=int, default=None, help="Seed used for model initialization, sampling, and training randomness")
    parser.add_argument("--cpu", action="store_true", help="强制使用CPU")
    parser.add_argument("--save-prefix", default="bcnn", help="保存文件名前缀")
    parser.add_argument("--run-id", default=None, help="自定义运行ID，默认使用时间戳")
    parser.add_argument("--no-augment", action="store_true", help="禁用语谱图数据增强")
    parser.add_argument("--no-balanced", action="store_true", help="禁用类别平衡采样")
    parser.add_argument("--mixup-alpha", type=float, default=0.4, help="Mixup 数据增强系数，0 表示关闭")
    # 交叉验证设置
    parser.add_argument("--cv-folds", type=int, default=5, help="交叉验证折数（>1 启用）")
    parser.add_argument("--folds", nargs="+", type=int, default=None, help="仅运行指定的CV折号，例如 --folds 2 3 4 5")
    parser.add_argument("--skip-completed-folds", action="store_true", help="若某折已存在完整结果JSON，则跳过该折并在CV汇总中复用")
    # Older training commands disabled these two optional bookkeeping steps.
    parser.add_argument("--no-run-history", "--no-auto-promote", action="store_true",
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument("--label-noise-rate", type=float, default=0.0, help="仅污染训练折标签的随机翻转比例，验证折保持干净")
    parser.add_argument("--label-noise-seed", type=int, default=None, help="训练标签噪声随机种子；默认使用 --seed 加 fold 号")

    parser.add_argument("--no-scheduler", action="store_true", help="禁用学习率调度器")
    parser.add_argument("--no-mc-dropout", action="store_true", help="推理阶段禁用MC Dropout（消融）")
    parser.add_argument("--feature-type", choices=["logmel", "mfcc_zcr", "logmel_deltas"], default="logmel", help="CNN输入特征类型")
    parser.add_argument("--class-weights", choices=["none", "auto"], default="none", help="交叉熵类权重")
    parser.add_argument("--center-loss-weight", type=float, default=0.0, help="中心损失系数，0表示关闭")
    parser.add_argument("--pooling", choices=["avg", "avgmax", "attn"], default="avg", help="特征聚合池化方式")
    parser.add_argument("--use-se", action="store_true", help="在卷积模块启用 SE 通道注意力")
    parser.add_argument("--use_whisper", action="store_true", help="使用Whisper进行特征融合")
    parser.add_argument("--whisper-only", action="store_true", help="仅使用 frozen Whisper embedding，不走声学卷积分支")
    parser.add_argument("--linear-head-only", action="store_true", help="使用单层线性分类头，不使用两层 MLP 分类器")
    parser.add_argument('--whisper_model', type=str, default='small', help='Whisper model to use (e.g., tiny, base, small, medium, large-v3)')
    parser.add_argument('--whisper_cache', type=str, default='whisper_models/cache_large', help='Whisper特征缓存目录')
    parser.add_argument('--whisper-pooling', choices=['mean', 'mean_std'], default='mean', help='Frozen Whisper temporal pooling')
    parser.add_argument('--no-whisper-global', dest='whisper_use_global', action='store_false', help='禁用 Whisper 全局向量模式（改为 tiled channels）')
    parser.set_defaults(whisper_use_global=True)
    parser.add_argument('--learned-proj', action='store_true', default=False, help='启用 learned projection（MLP）对 Whisper 全局向量进行可学习降维')
    parser.add_argument('--proj-dim', type=int, default=64, help='learned projection 输出维度（仅当 --learned-proj 启用时生效）')
    parser.add_argument("--use-audio-augmentation", action="store_true", help="启用音频层面的数据增强")
    # SpecAugment/噪声/平移的增强细粒度参数（可选）
    parser.add_argument("--time-mask-param", type=int, default=12, help="时间掩蔽最大宽度")
    parser.add_argument("--freq-mask-param", type=int, default=8, help="频率掩蔽最大宽度")
    parser.add_argument("--num-time-masks", type=int, default=2, help="每样本时间掩蔽次数")
    parser.add_argument("--num-freq-masks", type=int, default=2, help="每样本频率掩蔽次数")
    parser.add_argument("--time-mask-prob", type=float, default=0.8, help="时间掩蔽应用概率")
    parser.add_argument("--freq-mask-prob", type=float, default=0.8, help="频率掩蔽应用概率")
    parser.add_argument("--noise-prob", type=float, default=0.5, help="噪声增强应用概率")
    parser.add_argument("--noise-std", type=float, default=0.02, help="噪声标准差")
    parser.add_argument("--time-shift-prob", type=float, default=0.5, help="时间平移应用概率")
    parser.add_argument("--max-time-shift", type=int, default=8, help="时间平移最大帧数")

    # 新增：Dropout 位置/概率、KL/权重衰减退火
    parser.add_argument("--dropout-position", choices=["final_fc_only", "all_fc", "conv_and_fc"], default="final_fc_only", help="Dropout的位置策略")
    parser.add_argument("--dropout-p-conv", type=float, default=None, help="卷积层Dropout概率（None使用默认或按位置禁用）")
    parser.add_argument("--dropout-p-fc", type=float, default=0.1, help="全连接层Dropout概率")
    parser.add_argument("--no-egsg", action="store_true", help="禁用 EGSG（Energy-Guided Sparse Gating）（消融）")
    parser.add_argument("--kl-beta-start", type=float, default=0.0, help="KL退火起始系数")
    parser.add_argument("--kl-beta-end", type=float, default=1.0, help="KL退火结束系数")
    parser.add_argument("--kl-anneal-epochs", type=int, default=0, help="KL退火持续的epoch数（0关闭）")
    parser.add_argument("--use-bayes-layers", action="store_true", help="启用显式变分层（BayesConv2d/BayesLinear）")
    parser.add_argument("--prior-sigma", type=float, default=0.1, help="零均值高斯先验的标准差")
    parser.add_argument("--posterior-init-rho", type=float, default=-3.0, help="后验log-variance初始化（sigma = exp(rho / 2)）")

    config_path = Path(pre_args.config) if pre_args.config else Path(__file__).resolve().parent / "configs" / "SURE-BCNN.json"
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("model_type", "bcnn") != "bcnn" or config.get("save_prefix") == "MC-Dropout-SURBN":
        parser.error("This release supports the SURBN model only.")
    parser.set_defaults(**config)
    args = parser.parse_args(remaining)
    args.config = str(config_path)
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2")
    train_seed_was_explicit = args.train_seed is not None

    args.split_seed, args.train_seed = resolve_experiment_seeds(
        args.seed,
        args.split_seed,
        args.train_seed,
    )

    timestamp = datetime.now()
    timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    run_id = args.run_id or timestamp.strftime("%Y%m%d-%H%M%S")

    seed_everything(args.train_seed)

    casia_path = os.path.join(args.data_root, "CASIA", "CASIA")
    if not os.path.exists(casia_path):
        casia_path = os.path.join(args.data_root, "CASIA")
    
    dataset_dir_map = {
        "emodb": os.path.join(args.data_root, "EMODB"),
        "savee": os.path.join(args.data_root, "SAVEE"),
        "iemocap": os.path.join(args.data_root, "IEMOCAP"),
        "casia": casia_path,
    }
    data_path = dataset_dir_map[args.dataset]
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到数据集目录: {data_path}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    # 明确打印设备选择，便于确认是否在使用GPU
    if device.type == "cuda":
        try:
            cur_dev = torch.cuda.current_device()
            print(f"Using device: cuda ({torch.cuda.get_device_name(cur_dev)})")
        except Exception:
            print("Using device: cuda")
        if os.name == "nt":
            try:
                sys.stdout.reconfigure(encoding="utf-8")
                sys.stderr.reconfigure(encoding="utf-8")
            except Exception:
                pass
    else:
        print("Using device: cpu (CUDA unavailable or --cpu enabled)")

    processor = DataProcessor(config=vars(args))
    # 清除可能的旧缓存，避免维度不匹配
    processor.cnn_feature_cache.clear()
    processor.whisper_feature_cache.clear()
    augment_cfg = {
        "time_mask_param": args.time_mask_param,
        "freq_mask_param": args.freq_mask_param,
        "num_time_masks": args.num_time_masks,
        "num_freq_masks": args.num_freq_masks,
        "time_mask_prob": args.time_mask_prob,
        "freq_mask_prob": args.freq_mask_prob,
        "noise_prob": args.noise_prob,
        "noise_std": args.noise_std,
        "time_shift_prob": args.time_shift_prob,
        "max_time_shift": args.max_time_shift,
    }

    # 交叉验证
    if args.cv_folds and args.cv_folds > 1:
        # 准备 CV 所需的标签
        ds = args.dataset.lower()
        if ds == "emodb":
            # 使用路径模式以避免预先提取全量特征，仅获取标签与文件路径
            _, labels_cv, emotion_map_cv, file_paths_cv = processor.load_emodb_dataset_cnn(
                data_path, feature_type="path", use_whisper=args.use_whisper
            )
        elif ds == "savee":
            _, labels_cv, emotion_map_cv, file_paths_cv = processor.load_savee_dataset_cnn(
                data_path, feature_type="path", use_whisper=args.use_whisper
            )
        elif ds == "iemocap":
            _, labels_cv, emotion_map_cv, file_paths_cv = processor.load_iemocap_dataset_cnn(
                data_path, feature_type="path", use_whisper=args.use_whisper
            )
        elif ds == "casia":
            _, labels_cv, emotion_map_cv, file_paths_cv = processor.load_casia_dataset_cnn(
                data_path, feature_type="path", use_whisper=args.use_whisper
            )
        else:
            raise ValueError("不支持的数据集名称。请使用 'emodb'、'savee'、'iemocap' 或 'casia'")

        if args.use_whisper and processor.whisper_cache_root:
            precompute_raw_whisper_features(processor, file_paths_cv)

        # 交叉验证拆分器：样本级分层 KFold → (train_idx, val_idx)
        cv_rows = []

        cv_splits_iter = make_stratified_cv_splits(
            labels_cv,
            n_splits=args.cv_folds,
            split_seed=args.split_seed,
        )
        print(f"启用（{ds.upper()}）{args.cv_folds}折交叉验证")

        # 创建一个集中存放 CV 结果的根目录，便于后续查看与归档
        cv_root = Path("runs") / args.dataset / f"{args.save_prefix}_cv{args.cv_folds}_{run_id}"
        cv_root.mkdir(parents=True, exist_ok=True)
        cv_results_dir = cv_root / "results"
        cv_results_dir.mkdir(parents=True, exist_ok=True)
        selected_folds = None
        if args.folds:
            selected_folds = {int(fold) for fold in args.folds}
            invalid_folds = sorted(fold for fold in selected_folds if fold < 1 or fold > int(args.cv_folds))
            if invalid_folds:
                raise ValueError(f"--folds contains invalid fold numbers for cv_folds={args.cv_folds}: {invalid_folds}")
            print(f"Resume/partial CV mode: selected folds = {sorted(selected_folds)}")
        # 保存总体 CV 配置快照
        config_snapshot_cv = {"timestamp": timestamp_str, "run_id": str(run_id), "args": dict(vars(args))}
        with open(cv_root / "config.json", "w", encoding="utf-8") as fcv:
            json.dump(config_snapshot_cv, fcv, ensure_ascii=False, indent=2)

        for fold_idx, pair in enumerate(cv_splits_iter, start=1):
            fold_run_id = f"{run_id}-fold{fold_idx}"
            fold_run_root = cv_root / fold_run_id
            fold_result_path = fold_run_root / "results" / f"{args.save_prefix}_{args.dataset}_results.json"
            if selected_folds is not None and fold_idx not in selected_folds:
                print(f"[fold {fold_idx}] skipped because it is not in --folds {sorted(selected_folds)}")
                continue
            if args.skip_completed_folds and fold_result_path.exists():
                print(f"[fold {fold_idx}] existing result found, skipping completed fold: {fold_result_path.as_posix()}")
                continue
            train_idx, val_idx = pair
            # New independent-seed runs make partial fold retries reproducible.
            # Legacy configs retain the historical single initial seeding behavior.
            fold_train_seed = int(args.train_seed)
            if train_seed_was_explicit:
                seed_everything(fold_train_seed)
            whisper_preprocess_info = None

            split_indices = {
                "train": list(map(int, train_idx)),
                "val": list(map(int, val_idx)),
            }

            # --- 每折开始：清除所有跨折缓存，确保无跨折特征污染 ---
            processor.cnn_feature_cache.clear()
            processor.whisper_feature_cache.clear()

            # --- 折内 PCA：在本折训练集上单独 fit，避免跨折数据泄露 ---
            _DS_KEY_MAP = {"emodb": "EMODB", "savee": "SAVEE", "iemocap": "IEMOCAP", "casia": "CASIA"}
            ds_key = _DS_KEY_MAP.get(ds, ds.upper())
            if args.use_whisper and processor.whisper_cache_root:
                pca_fold = _fit_fold_pca(
                    file_paths_cv,
                    train_idx,
                    processor.whisper_cache_root,
                    data_root=args.data_root,
                )
                if pca_fold is not None:
                    processor.whisper_pca_map[ds_key] = pca_fold
                    print(f"[fold {fold_idx}] PCA 已在训练集 ({len(train_idx)} 样本) 上重新 fit → 写入 {ds_key}")
                else:
                    # 样本不足时，用 None 哨兵值占位，显式表示本折不使用 PCA。
                    processor.whisper_pca_map[ds_key] = None
                    print(f"[fold {fold_idx}] 警告：可用训练样本不足，无法 fit 折内 PCA，Whisper 特征将以原始维度使用（不降维）")

            # 固定当前折的划分，构建加载器
            loaders, feature_shape, num_classes, emotion_mapping, norm_stats = processor.prepare_cnn_data(
                args.dataset,
                data_path,
                batch_size=args.batch_size,
                random_state=args.train_seed,
                augment=not args.no_augment,
                augment_config=augment_cfg,
                balanced_sampling=not args.no_balanced,
                feature_type=args.feature_type,
                split_indices=split_indices,
                use_audio_augmentation=args.use_audio_augmentation,
                use_whisper=args.use_whisper,
                label_noise_rate=args.label_noise_rate,
                label_noise_seed=(args.label_noise_seed if args.label_noise_seed is not None else args.train_seed + fold_idx),
            )

            # 每折独立运行目录（放在 CV 根目录下）
            fold_run_id = f"{run_id}-fold{fold_idx}"
            fold_run_root = cv_root / fold_run_id
            fold_run_models_dir = fold_run_root / "models"
            fold_run_results_dir = fold_run_root / "results"
            fold_run_plots_dir = fold_run_root / "plots"
            for directory in (fold_run_root, fold_run_models_dir, fold_run_results_dir, fold_run_plots_dir):
                directory.mkdir(parents=True, exist_ok=True)

            # 保存折划分索引
            with open(fold_run_root / "split_indices.json", "w", encoding="utf-8") as sf:
                json.dump(split_indices, sf, ensure_ascii=False, indent=2)
            if norm_stats.get("label_noise"):
                with open(fold_run_root / "label_noise.json", "w", encoding="utf-8") as lnf:
                    json.dump(norm_stats["label_noise"], lnf, ensure_ascii=False, indent=2)
            # 保存折配置
            config_snapshot_fold = {"timestamp": timestamp_str, "run_id": fold_run_id, "args": dict(vars(args))}
            config_snapshot_fold["args"]["fold_train_seed"] = fold_train_seed
            with open(fold_run_root / "config.json", "w", encoding="utf-8") as fcfg:
                json.dump(config_snapshot_fold, fcfg, ensure_ascii=False, indent=2)

            if args.use_whisper:
                saved_fold_pca = processor.whisper_pca_map.get(ds_key) if processor.whisper_cache_root else None
                whisper_preprocess_info = _save_fold_whisper_preprocess_artifacts(
                    fold_run_root=fold_run_root,
                    dataset_key=ds_key,
                    pca_obj=saved_fold_pca,
                    train_sample_count=len(train_idx),
                    whisper_cache_root=processor.whisper_cache_root,
                )
                if whisper_preprocess_info["mode"] == "pca":
                    print(
                        f"[fold {fold_idx}] Saved fold-specific Whisper PCA -> "
                        f"{whisper_preprocess_info['pca_path']}"
                    )
                else:
                    print(f"[fold {fold_idx}] Saved Whisper preprocessing metadata (raw features, no fold PCA).")

            # 训练与评估（统一使用 CNN 模型路径）
            if args.use_whisper and getattr(processor, 'whisper_use_global', False):
                # 直接从递内 PCA 对象加载维度，避免 get_whisper_feature_dim() 返回原始维度
                _fold_pca_obj = processor.whisper_pca_map.get(ds_key) if args.use_whisper and processor.whisper_cache_root else None
                if _fold_pca_obj is not None:
                    gf_dim = int(getattr(_fold_pca_obj, 'n_components_', 128))
                else:
                    gf_dim = _infer_whisper_feature_dim_without_pca(processor, ds_key)
                    print(
                        f"[fold {fold_idx}] Fold-specific PCA unavailable; "
                        f"falling back to raw Whisper feature dim={gf_dim}."
                    )
            else:
                gf_dim = 0
            model = BayesianCNN(
                feature_shape,
                num_classes,
                global_feat_dim=gf_dim,
                whisper_only=args.whisper_only,
                linear_head_only=args.linear_head_only,
                learned_proj_enabled=args.learned_proj,
                proj_dim=(args.proj_dim if args.learned_proj else None),
                mc_dropout=False,
                pooling=args.pooling,
                use_se=args.use_se,
                use_attention=bool(getattr(args, "use_attention", False)),
                dropout_p_conv=args.dropout_p_conv,
                dropout_p_fc=args.dropout_p_fc,
                dropout_position=args.dropout_position,
                use_egsg=(not args.no_egsg),
                use_bayes_layers=args.use_bayes_layers,
                prior_sigma=args.prior_sigma,
                posterior_init_rho=args.posterior_init_rho,
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=(0.0 if args.use_bayes_layers else args.weight_decay))
            scheduler = None if args.no_scheduler else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

            # 类权重（如启用）
            ce_weight_tensor = None
            if args.class_weights == "auto":
                try:
                    y_train = torch.tensor(loaders["train"].dataset.labels)
                    class_counts = torch.bincount(y_train, minlength=num_classes).float()
                    ce_weights = 1.0 / (class_counts + 1e-6)
                    ce_weights = ce_weights / ce_weights.sum() * num_classes
                    ce_weight_tensor = ce_weights.to(device)
                    print(f"[fold {fold_idx}] 启用类权重（auto）：{ce_weights.tolist()}")
                except Exception as e:
                    print(f"[fold {fold_idx}] 警告：类权重计算失败，回退到无权重。原因：{e}")
                    ce_weight_tensor = None
            criterion = nn.CrossEntropyLoss(weight=ce_weight_tensor, label_smoothing=args.label_smoothing)

            # 中心损失（如启用）
            center_criterion = None
            center_optimizer = None
            if args.center_loss_weight > 0.0:
                try:
                    if hasattr(model, "classifier") and isinstance(model.classifier[1], nn.Linear):
                        feat_dim = model.classifier[1].in_features
                    else:
                        with torch.no_grad():
                            dummy = torch.zeros(1, *feature_shape).to(device)
                            feat_dim = model._forward_features(dummy).shape[1]
                    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim).to(device)
                    center_optimizer = torch.optim.SGD(center_criterion.parameters(), lr=0.5)
                    print(f"[fold {fold_idx}] 启用中心损失：feat_dim={feat_dim}, weight={args.center_loss_weight}")
                except Exception as e:
                    print(f"[fold {fold_idx}] 警告：中心损失初始化失败，已禁用。原因：{e}")
                    center_criterion = None
                    center_optimizer = None

            history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
            best_val_acc = 0.0
            best_state = None
            val_loader = loaders.get("val")

            for epoch in range(1, args.epochs + 1):
                if args.kl_anneal_epochs and args.kl_anneal_epochs > 0:
                    kl_beta = kl_annealing_weight(
                        epoch, args.kl_anneal_epochs, args.kl_beta_start, args.kl_beta_end
                    )
                    for pg in optimizer.param_groups:
                        pg["weight_decay"] = 0.0 if args.use_bayes_layers else (args.weight_decay * kl_beta)
                else:
                    kl_beta = float(args.kl_beta_end) if args.use_bayes_layers else None

                train_loss, train_acc = train_one_epoch(
                    model,
                    loaders["train"],
                    optimizer,
                    criterion,
                    device,
                    mixup_alpha=max(args.mixup_alpha, 0.0),
                    center_criterion=center_criterion,
                    center_optimizer=center_optimizer,
                    center_weight=max(args.center_loss_weight, 0.0),
                    kl_beta=kl_beta,
                    dataset_size=(len(loaders["train"].dataset) if hasattr(loaders["train"], "dataset") else None),
                )

                # 打印 KL 退火是否真实生效（raw KL 与按训练脚本缩放后的项）
                if kl_beta is not None and hasattr(model, "kl_divergence"):
                    try:
                        with torch.no_grad():
                            kl_raw = float(model.kl_divergence().detach().cpu().item())
                        N = len(loaders["train"].dataset) if hasattr(loaders.get("train"), "dataset") else None
                        if N is not None and int(N) > 0:
                            kl_per_sample = kl_raw / float(N)
                            kl_scaled = float(kl_beta) * kl_per_sample
                            print(
                                f"[fold {fold_idx}][Epoch {epoch}] KL: raw={kl_raw:.3e}, "
                                f"per_sample={kl_per_sample:.3e}, beta={float(kl_beta):.3f}, beta*KL/N={kl_scaled:.3e}"
                            )
                        else:
                            print(
                                f"[fold {fold_idx}][Epoch {epoch}] KL: raw={kl_raw:.3e}, beta={float(kl_beta):.3f}"
                            )
                    except Exception as e:
                        print(f"[fold {fold_idx}][Epoch {epoch}] KL: 计算失败（不影响训练）：{e}")
                history["train_loss"].append(train_loss)
                history["train_acc"].append(train_acc)

                if val_loader is not None:
                    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
                else:
                    raise RuntimeError(
                        f"[fold {fold_idx}] Epoch {epoch}: 无有效验证集，无法监控训练进度。"
                        " 请确保 cv_folds > 1 且数据集有足够样本。"
                    )
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                if scheduler is not None:
                    scheduler.step()

                if best_state is None or val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = _snapshot_state_dict(model)

                print(
                    f"[fold {fold_idx}] Epoch {epoch:03d}/{args.epochs} | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%"
                )

            if best_state is not None:
                model.load_state_dict(best_state)
                fold_model_path = fold_run_models_dir / f"{args.save_prefix}_best_model.pth"
                torch.save(best_state, fold_model_path)

            # 评估当前折：使用验证集，若无则报错
            model.eval()
            val_loader = loaders.get("val")
            if val_loader is not None and hasattr(val_loader, "dataset") and len(val_loader.dataset) > 0:
                eval_loader = val_loader
                eval_source = "验证集"
            else:
                raise RuntimeError(
                    f"[fold {fold_idx}] 无有效验证集，无法进行最终评估。"
                    " 请确保 cv_folds > 1 且数据集有足够样本。"
                )

            confidence_results = monte_carlo_predict_with_confidence(
                model, eval_loader, device=device, mc_samples=args.mc_samples, enable_mc_dropout=not args.no_mc_dropout
            )
            targets = confidence_results["targets"]
            preds = confidence_results["predictions"]
            prob_means = confidence_results["mean_probs"]
            prob_vars = confidence_results["var_probs"]

            accuracy = accuracy_score(targets, preds)
            precision, recall, weighted_f1, support = precision_recall_fscore_support(
                targets, preds, average="weighted", zero_division=0
            )
            per_class = precision_recall_fscore_support(targets, preds, average=None, zero_division=0)
            per_class_precision, per_class_recall, per_class_f1, per_class_support = per_class
            uar = float(np.mean(per_class_recall))
            macro_f1 = float(np.mean(per_class_f1))
            try:
                roc_auc = float(roc_auc_score(targets, prob_means.detach().cpu().numpy(), multi_class="ovr", average="macro"))
            except Exception:
                roc_auc = None
            reliability_metrics = compute_reliability_summary(
                targets,
                prob_means.detach().cpu().numpy(),
                n_bins=15,
            )

            prediction_csv_path = write_prediction_table(
                fold_run_results_dir / "predictions.csv",
                fold=fold_idx,
                dataset_indices=val_idx,
                file_paths=[str(file_paths_cv[int(index)]) for index in val_idx],
                true_labels=targets,
                probabilities=prob_means.detach().cpu().numpy(),
                extra_columns={
                    "mutual_information": confidence_results["mutual_information"],
                    "mean_ci_width": confidence_results["mean_ci_width"],
                },
            )

            f1_consistent = float(weighted_f1)
            class_report = classification_report(
                targets, preds, target_names=list(emotion_mapping.keys()), digits=4, zero_division=0
            )
            cm = confusion_matrix(targets, preds)

            history_serializable = {k: [float(v) for v in vals] for k, vals in history.items()}
            feature_shape_serializable = tuple(int(dim) for dim in feature_shape)
            norm_stats_serializable = {k: (float(v) if isinstance(v, (float, int, np.floating, np.integer)) else v) for k, v in norm_stats.items()}

            results = {
                "timestamp": timestamp_str,
                "run_id": fold_run_id,
                "dataset": args.dataset,
                "num_classes": num_classes,
                "feature_shape": feature_shape_serializable,
                "normalization": norm_stats_serializable,
                "mc_samples": args.mc_samples,
                "label_noise": norm_stats.get("label_noise"),
                "metrics": {
                    "accuracy": float(accuracy),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1_consistent),
                    "weighted_f1": float(weighted_f1),
                    "uar": float(uar),
                    "macro_f1": float(macro_f1),
                    "roc_auc_macro_ovr": roc_auc if roc_auc is not None else None,
                    "reliability": {
                        "ece": float(reliability_metrics["ece"]),
                        "nll": float(reliability_metrics["nll"]),
                        "brier_score": float(reliability_metrics["brier_score"]),
                        "aurc": float(reliability_metrics["aurc"]),
                        "calibration_curve": reliability_metrics["calibration_curve"],
                        "risk_coverage_curve": reliability_metrics["risk_coverage_curve"],
                    },
                    "per_class": {
                        "precision": [float(x) for x in per_class_precision],
                        "recall": [float(x) for x in per_class_recall],
                        "f1": [float(x) for x in per_class_f1],
                        "support": [int(x) for x in per_class_support],
                    },
                },
                "history": history_serializable,
                "best_val_accuracy": float(best_val_acc),
                "classification_report": class_report,
                "emotion_mapping": emotion_mapping,
                "uncertainty": {
                    "mean_epistemic": float(prob_vars.mean().item()),
                    "mean_confidence": float(prob_means.max(dim=1).values.mean().item()),
                    "confidence_intervals": {
                        "prob_ci_lower": confidence_results["probs_ci_lower"].tolist(),
                        "prob_ci_upper": confidence_results["probs_ci_upper"].tolist(),
                        "logit_ci_lower": confidence_results["logits_ci_lower"].tolist(),
                        "logit_ci_upper": confidence_results["logits_ci_upper"].tolist(),
                        "ci_width_mean": float(torch.tensor(confidence_results["mean_ci_width"]).mean().item()),
                        "ci_width_std": float(torch.tensor(confidence_results["mean_ci_width"]).std().item()),
                    },
                    "uncertainty_measures": {
                        "predictive_entropy": confidence_results["predictive_entropy"],
                        "mutual_information": confidence_results["mutual_information"],
                        "coefficient_of_variation": confidence_results["coefficient_of_variation"],
                        "mean_predictive_entropy": float(torch.tensor(confidence_results["predictive_entropy"]).mean().item()),
                        "mean_mutual_information": float(torch.tensor(confidence_results["mutual_information"]).mean().item()),
                        "mean_coefficient_of_variation": float(torch.tensor(confidence_results["coefficient_of_variation"]).mean().item()),
                    },
                },
                "config": dict(config_snapshot_fold["args"]),
            }

            json_path = fold_run_results_dir / f"{args.save_prefix}_{args.dataset}_results.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            training_plot_path = plot_training_curves(history, fold_run_plots_dir / f"{args.dataset}_training_curves.png")
            confusion_matrix_path = save_confusion_matrix(
                cm,
                list(emotion_mapping.keys()),
                fold_run_plots_dir / f"{args.dataset}_confusion_matrix.png",
                dataset_name=args.dataset,
            )
            confidence_plot_path = plot_confidence_intervals(confidence_results, emotion_mapping, fold_run_plots_dir / f"{args.dataset}_confidence_intervals.png")
            uncertainty_by_class_path = plot_uncertainty_by_class(confidence_results, targets, emotion_mapping, fold_run_plots_dir / f"{args.dataset}_uncertainty_by_class.png")
            reliability_diagram_path = fold_run_plots_dir / f"{args.dataset}_reliability_diagram.png"
            risk_coverage_path = fold_run_plots_dir / f"{args.dataset}_risk_coverage_curve.png"
            plot_reliability_diagram(
                {
                    "bins": reliability_metrics["calibration_curve"]["bins"],
                    "bin_acc": reliability_metrics["calibration_curve"]["bin_accuracy"],
                    "bin_conf": reliability_metrics["calibration_curve"]["bin_confidence"],
                    "bin_count": reliability_metrics["calibration_curve"]["bin_count"],
                },
                reliability_diagram_path,
                f"{args.dataset.upper()} Reliability (ECE={reliability_metrics['ece']:.3f})",
            )
            plot_risk_coverage_curve(
                reliability_metrics["risk_coverage_curve"],
                risk_coverage_path,
                f"{args.dataset.upper()} Risk-Coverage (AURC={reliability_metrics['aurc']:.4f})",
            )

            report_path = fold_run_results_dir / f"{args.save_prefix}_{args.dataset}_classification_report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(class_report)

            run_metadata = {
                "timestamp": timestamp_str,
                "run_id": fold_run_id,
                "dataset": args.dataset,
                "save_prefix": args.save_prefix,
                "accuracy": round(float(accuracy), 6),
                "precision": round(float(precision), 6),
                "recall": round(float(recall), 6),
                "f1": round(float(f1_consistent), 6),
                "best_val_accuracy": round(float(best_val_acc), 6),
                "ece": round(float(reliability_metrics["ece"]), 6),
                "nll": round(float(reliability_metrics["nll"]), 6),
                "brier_score": round(float(reliability_metrics["brier_score"]), 6),
                "aurc": round(float(reliability_metrics["aurc"]), 6),
                "mc_samples": args.mc_samples,
                "epochs": len(history["train_loss"]),
                "batch_size": args.batch_size,
                "lr": args.lr,
                "label_smoothing": args.label_smoothing,
                "label_noise_rate": args.label_noise_rate,
                "label_noise_corrupted": int((norm_stats.get("label_noise") or {}).get("num_corrupted", 0)),
                "mixup_alpha": args.mixup_alpha,
                "balanced_sampling": int(not args.no_balanced),
                "augment": int(args.use_audio_augmentation),
                "run_dir": str(fold_run_root.as_posix()),
                "results_json": str(json_path.as_posix()),
                "classification_report": str(report_path.as_posix()),
                "training_plot": str(training_plot_path.as_posix()),
                "confusion_matrix": str(confusion_matrix_path.as_posix()),
                "confidence_intervals": str(confidence_plot_path.as_posix()),
                "uncertainty_by_class": str(uncertainty_by_class_path.as_posix()),
                "reliability_diagram": str(reliability_diagram_path.as_posix()),
                "risk_coverage_curve": str(risk_coverage_path.as_posix()),
                "predictions_csv": str(prediction_csv_path.as_posix()),
                "model_checkpoint": str((fold_run_models_dir / f"{args.save_prefix}_best_model.pth").as_posix()),
            }
            if whisper_preprocess_info is not None:
                run_metadata["whisper_preprocess"] = whisper_preprocess_info

            run_metadata["eval_source"] = eval_source
            with open(fold_run_root / "metadata.json", "w", encoding="utf-8") as f:
                json.dump(run_metadata, f, ensure_ascii=False, indent=2)

            print(f"=== [fold {fold_idx}] 评估指标（{eval_source}） ===")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-score: {f1_consistent:.4f}")
            print(f"UAR: {uar:.4f}")
            print(f"Macro-F1: {macro_f1:.4f}")
            if roc_auc is not None:
                print(f"ROC-AUC(macro ovr): {roc_auc:.4f}")
            print(f"ECE: {reliability_metrics['ece']:.4f}")
            print(f"NLL: {reliability_metrics['nll']:.4f}")
            print(f"Brier Score: {reliability_metrics['brier_score']:.4f}")
            print(f"AURC: {reliability_metrics['aurc']:.4f}")
            print("==================")

            cv_rows.append({
                "fold": fold_idx,
                "accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
                "ece": float(reliability_metrics["ece"]),
                "nll": float(reliability_metrics["nll"]),
                "brier_score": float(reliability_metrics["brier_score"]),
                "aurc": float(reliability_metrics["aurc"]),
                "best_val_accuracy": float(best_val_acc),
                "label_noise_rate": float(args.label_noise_rate),
                "label_noise_corrupted": int((norm_stats.get("label_noise") or {}).get("num_corrupted", 0)),
                "run_dir": fold_run_root.as_posix(),
            })

        # 保存CV汇总
        # Rebuild CV rows from all completed fold result files so resume runs
        # include folds that were skipped because they were already complete.
        completed_cv_rows = []
        for completed_fold_idx in range(1, int(args.cv_folds) + 1):
            completed_fold_root = cv_root / f"{run_id}-fold{completed_fold_idx}"
            completed_json = completed_fold_root / "results" / f"{args.save_prefix}_{args.dataset}_results.json"
            if not completed_json.exists():
                continue
            try:
                with open(completed_json, "r", encoding="utf-8") as cf:
                    completed_payload = json.load(cf)
                completed_metrics = completed_payload.get("metrics", {})
                completed_reliability = completed_metrics.get("reliability", {})
                completed_cv_rows.append({
                    "fold": completed_fold_idx,
                    "accuracy": float(completed_metrics["accuracy"]),
                    "macro_f1": float(completed_metrics["macro_f1"]),
                    "ece": float(completed_reliability["ece"]),
                    "nll": float(completed_reliability["nll"]),
                    "brier_score": float(completed_reliability["brier_score"]),
                    "aurc": float(completed_reliability["aurc"]),
                    "best_val_accuracy": float(completed_payload.get("best_val_accuracy", 0.0)),
                    "label_noise_rate": float(((completed_payload.get("label_noise") or {}).get("rate", args.label_noise_rate))),
                    "label_noise_corrupted": int(((completed_payload.get("label_noise") or {}).get("num_corrupted", 0))),
                    "run_dir": completed_fold_root.as_posix(),
                })
            except Exception as e:
                print(f"[fold {completed_fold_idx}] warning: failed to load completed fold result for CV summary: {e}")
        if completed_cv_rows:
            cv_rows = sorted(completed_cv_rows, key=lambda row: int(row["fold"]))
            print(f"CV summary will use {len(cv_rows)}/{args.cv_folds} completed fold result files from {cv_root.as_posix()}")

        accs = np.array([r["accuracy"] for r in cv_rows], dtype=float)
        mfs = np.array([r["macro_f1"] for r in cv_rows], dtype=float)
        eces = np.array([r["ece"] for r in cv_rows], dtype=float)
        nlls = np.array([r["nll"] for r in cv_rows], dtype=float)
        briers = np.array([r["brier_score"] for r in cv_rows], dtype=float)
        aurcs = np.array([r["aurc"] for r in cv_rows], dtype=float)
        cv_summary = {
            "dataset": args.dataset,
            "save_prefix": args.save_prefix,
            "folds": int(len(cv_rows)),
            "expected_folds": int(args.cv_folds),
            "complete": bool(len(cv_rows) == int(args.cv_folds)),
            "seed": int(args.seed),
            "split_seed": int(args.split_seed),
            "train_seed": int(args.train_seed),
            "label_noise_rate": float(args.label_noise_rate),
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std(ddof=1) if len(accs) > 1 else 0.0),
            "macro_f1_mean": float(mfs.mean()),
            "macro_f1_std": float(mfs.std(ddof=1) if len(mfs) > 1 else 0.0),
            "ece_mean": float(eces.mean()),
            "ece_std": float(eces.std(ddof=1) if len(eces) > 1 else 0.0),
            "nll_mean": float(nlls.mean()),
            "nll_std": float(nlls.std(ddof=1) if len(nlls) > 1 else 0.0),
            "brier_score_mean": float(briers.mean()),
            "brier_score_std": float(briers.std(ddof=1) if len(briers) > 1 else 0.0),
            "aurc_mean": float(aurcs.mean()),
            "aurc_std": float(aurcs.std(ddof=1) if len(aurcs) > 1 else 0.0),
        }
        # 将 CV 汇总写入 CV 根目录下的 results 子目录
        cv_summary_path = cv_results_dir / f"{args.save_prefix}_{args.dataset}_cv{args.cv_folds}_summary.json"
        with open(cv_summary_path, "w", encoding="utf-8") as sf:
            json.dump(cv_summary, sf, ensure_ascii=False, indent=2)
        print(
            f"📊 CV 汇总已保存: {cv_summary_path.as_posix()}\n"
            f"  - accuracy: {cv_summary['accuracy_mean']:.4f} ± {cv_summary['accuracy_std']:.4f}\n"
            f"  - macro_f1: {cv_summary['macro_f1_mean']:.4f} ± {cv_summary['macro_f1_std']:.4f}\n"
            f"  - ece: {cv_summary['ece_mean']:.4f} ± {cv_summary['ece_std']:.4f}\n"
            f"  - nll: {cv_summary['nll_mean']:.4f} ± {cv_summary['nll_std']:.4f}\n"
            f"  - brier_score: {cv_summary['brier_score_mean']:.4f} ± {cv_summary['brier_score_std']:.4f}\n"
            f"  - aurc: {cv_summary['aurc_mean']:.4f} ± {cv_summary['aurc_std']:.4f}"
        )

        if cv_summary["complete"]:
            fold_dirs = [cv_root / f"{run_id}-fold{i}" for i in range(1, args.cv_folds + 1)]
            temperature = calibrate_folds(fold_dirs, cv_results_dir, file_paths_cv, labels_cv)
            print(f"OOF calibration temperature: {temperature:.2f}")


if __name__ == "__main__":
    main()
