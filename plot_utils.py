import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_training_history(history):
    epochs = range(1, len(history['loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['loss'], marker='o', linewidth=2)
    plt.title("Training Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['accuracy'], marker='o', color='green', linewidth=2)
    plt.title("Training Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)

    plt.tight_layout()

def plot_cm_and_cr(true_labels, pred_labels, class_names, normalize=True):

    #Confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)

    if normalize:
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        data = cm_normalized
        fmt = '.2f' #format string
    else:
        data = cm
        fmt = 'd'

    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    sns.heatmap(data, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Normalized)" if normalize else "Confusion Matrix")

    #Classification report
    report_dict = classification_report(true_labels, pred_labels, target_names=class_names, output_dict=True)
    metrics = ['precision', 'recall', 'f1-score']
    report_data = {cls: [report_dict[cls][m] for m in metrics] for cls in class_names}
    df = pd.DataFrame(report_data, index=metrics).T

    plt.subplot(1,2,2)
    sns.heatmap(df, annot=True, fmt=".2f", cmap='Greens', cbar=True)
    plt.title("Classification Report")
    plt.ylabel("Classes")
    plt.xlabel("Metrics")

    plt.tight_layout()
    plt.show()