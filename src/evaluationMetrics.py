from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def evaluate_model(model, X_val, y_val, threshold=0.5, model_name="Model"):
    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

    metrics = {
        "Model": model_name,
        "Próg (Threshold)": threshold,
        "Trafność (Accuracy)": accuracy_score(y_val, y_pred),
        "Czułość (Recall / Sensitivity)": recall_score(y_val, y_pred, zero_division=0),
        "Specyficzność (Specificity)": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "Precyzja (Precision)": precision_score(y_val, y_pred, zero_division=0),
        "F1-score": f1_score(y_val, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_val, y_proba),
        "PR-AUC": average_precision_score(y_val, y_proba)
    }

    print(f"=== Wyniki ewaluacji: {model_name} (próg = {threshold}) ===")
    for k, v in metrics.items():
        if k not in ["Model", "Próg (Threshold)"]:
            print(f"{k:<32}: {v:.4f}")
    print(f"Macierz pomyłek: TP={tp}, FP={fp}, FN={fn}, TN={tn}\n")

    return metrics