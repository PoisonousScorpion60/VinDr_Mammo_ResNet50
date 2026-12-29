from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc


def save_curves(history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if history.get("train_loss"):
        plt.figure()
        plt.plot(history["train_loss"], label="train")
        plt.plot(history["val_loss"], label="validation")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "loss_curve.png", dpi=200)
        plt.close()


def save_evaluation(y_true, y_prob, output_dir, threshold=0.5):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    # 行=真实标签，列=预测标签，恶性在前：[[TP, FN], [FP, TN]]
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Malignant", "Benign"])
    disp.plot(values_format="d")
    disp.ax_.set_xlabel("Predicted label")
    disp.ax_.set_ylabel("True label")
    for text, tag in zip(disp.text_.ravel(), ["TP", "FN", "FP", "TN"]):
        text.set_text(f"{text.get_text()}\n({tag})")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close()

    if len(set(np.asarray(y_true).tolist())) == 2:
        from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        score = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {score:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / "roc_curve.png", dpi=200)
        plt.close()

        recall, precision, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        plt.figure()
        plt.plot(recall, precision, label=f"PR-AUC (AP) = {ap:.4f}")
        plt.xlabel("Recall (Sensitivity)")
        plt.ylabel("Precision")
        plt.ylim(0, 1.05)
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(output_dir / "pr_curve.png", dpi=200)
        plt.close()
