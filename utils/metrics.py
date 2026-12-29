import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve)


def select_threshold(y_true, y_prob):
    """在验证集上按 Youden's J（sensitivity + specificity - 1）选择最佳阈值。"""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    # 排除 inf 阈值后取 J 最大处
    best_idx = int(np.argmax(np.where(finite, j, -np.inf)))
    threshold = float(thresholds[best_idx])
    if not np.isfinite(threshold) or threshold <= 0.0 or threshold >= 1.0:
        return 0.5
    return threshold


def calculate_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    # 统一布局：行=真实标签（恶性在前），列=预测标签（恶性在前），即
    # [[TP, FN], [FP, TN]]，与评估表一致
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    tp, fn, fp, tn = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    try:
        both_classes = len(np.unique(y_true)) == 2
        auc = roc_auc_score(y_true, y_prob) if both_classes else float("nan")
        # PR-AUC 使用 AP（average_precision_score），避免梯形积分对 PR 曲线的插值偏差
        pr_auc = average_precision_score(y_true, y_prob) if both_classes else float("nan")
    except ValueError:
        auc = float("nan")
        pr_auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
    }
