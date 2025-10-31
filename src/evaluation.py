import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score
)
import numpy as np
import pandas as pd

class CreditEvaluator:
    @staticmethod
    def plot_metrics(y_true, y_pred, y_proba, model_name):
        """Plot comprehensive evaluation metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{model_name} - Credit Scoring Performance', fontsize=16)
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        axes[0,0].plot(fpr, tpr, label=f'AUC = {auc:.3f}')
        axes[0,0].plot([0,1], [0,1], 'k--')
        axes[0,0].set_xlabel('False Positive Rate')
        axes[0,0].set_ylabel('True Positive Rate')
        axes[0,0].set_title('ROC Curve')
        axes[0,0].legend()
        
        # Precision-Recall
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        axes[0,1].plot(recall, precision)
        axes[0,1].set_xlabel('Recall')
        axes[0,1].set_ylabel('Precision')
        axes[0,1].set_title('Precision-Recall Curve')
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1,0])
        axes[1,0].set_title('Confusion Matrix')
        axes[1,0].set_ylabel('True')
        axes[1,0].set_xlabel('Predicted')
        
        # Feature Importance (if available)
        axes[1,1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def print_detailed_report(y_true, y_pred, y_proba):
        """Print classification report"""
        print("\n" + "="*60)
        print("DETAILED CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(y_true, y_pred, target_names=['Bad Credit', 'Good Credit']))
        
        auc = roc_auc_score(y_true, y_proba)
        f1 = f1_score(y_true, y_pred)
        print(f"ROC-AUC Score: {auc:.4f}")
        print(f"F1-Score: {f1:.4f}")