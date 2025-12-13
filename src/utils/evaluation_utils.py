"""
Detailed evaluation utilities for Spam Detection.

This module contains evaluation functions with visualizations specific
to Binary Classification (Confusion Matrix, ROC Curve, etc.).
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc

from utils.utils import save_plot # Assure-toi que cette fonction existe ou adapte l'import

def evaluate_model_detailed(model, X, y, model_name="Model"):
    """
    Perform detailed evaluation with visualizations for Classification.
    
    Args:
        model: Trained classifier
        X: Feature matrix
        y: True labels
        model_name: Name for plots
        
    Returns:
        Dictionary with detailed metrics
    """
    print(f"Detailed evaluation of {model_name}...")
    
    # 1. Predictions (Classes & Probabilities)
    y_pred = model.predict(X)
    
    # Certains modèles (comme SVM) n'ont pas predict_proba par défaut
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1] # Probabilité d'être SPAM (classe 1)
    else:
        y_prob = None
    
    # 2. Calculate standard metrics via Evaluator
    from spam_detection.evaluator import Evaluator
    evaluator = Evaluator()
    metrics = evaluator.calculate_metrics(y, y_pred)
    
    # 3. Create Visualizations
    _create_classification_plots(y, y_pred, y_prob, model_name)
    
    # 4. Business Analysis (False Positives impact)
    business_impact = _analyze_business_impact(y, y_pred)
    
    return {
        'metrics': metrics,
        'business_impact': business_impact,
        'predictions': y_pred
    }

def _create_classification_plots(y_true, y_pred, y_prob, model_name):
    """Generates Confusion Matrix and ROC Curve."""
    
    # Setup de la figure (2 graphiques côte à côte)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'{model_name} - Classification Performance', fontsize=16, fontweight='bold')
    
    # --- PLOT 1: Confusion Matrix ---
    cm = confusion_matrix(y_true, y_pred)
    
    # On utilise Seaborn pour une belle heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    axes[0].set_title('Confusion Matrix')
    
    # --- PLOT 2: ROC Curve (si probabilités dispo) ---
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[1].set_xlim([0.0, 1.0])
        axes[1].set_ylim([0.0, 1.05])
        axes[1].set_xlabel('False Positive Rate')
        axes[1].set_ylabel('True Positive Rate')
        axes[1].set_title('Receiver Operating Characteristic (ROC)')
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.3)
    else:
        # Si pas de probas, on affiche la distribution des classes prédites
        pd.Series(y_pred).value_counts().plot(kind='bar', ax=axes[1], color=['green', 'red'])
        axes[1].set_title('Predicted Class Distribution')
        axes[1].set_xticklabels(['Ham', 'Spam'], rotation=0)

    plt.tight_layout()
    
    # Sauvegarde (si save_plot existe dans utils/utils.py)
    try:
        save_plot(f'{model_name.lower()}_evaluation.png')
    except Exception as e:
        print(f"Could not save plot: {e}")
        
    plt.show()

def _analyze_business_impact(y_true, y_pred):
    """
    Analyze the 'cost' of errors.
    Context: Losing an important email (FP) is worse than seeing a Spam (FN).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    total = len(y_true)
    
    print("\n=== BUSINESS IMPACT ANALYSIS ===")
    print(f"✅ Correctly Filtered Spams (TP): {tp}")
    print(f"✅ Safe Emails Delivered (TN): {tn}")
    print(f"⚠️ Spams in Inbox (FN - Annoyance): {fn}")
    print(f"🚨 Important Emails Lost (FP - Critical): {fp}")
    
    # Exemple de métrique métier arbitraire (Score de satisfaction)
    # Perdre un mail (-10 pts) est pire que recevoir un spam (-1 pt)
    satisfaction_score = (tp * 1) + (tn * 1) - (fn * 1) - (fp * 10)
    
    return {
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "critical_errors_rate": fp / total,
        "satisfaction_score": satisfaction_score
    }