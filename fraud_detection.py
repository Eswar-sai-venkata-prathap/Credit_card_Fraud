"""
Credit Card Fraud Detection using XGBoost Classifier

Production-ready ML pipeline:
- XGBoost supervised classifier (replaces Isolation Forest)
- Train/Test split (80/20)
- SMOTE for class imbalance handling
- Model saved as .pkl for API use
- Full evaluation: Accuracy, F1, ROC-AUC, Confusion Matrix
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score,
    roc_auc_score, confusion_matrix, f1_score
)
from imblearn.over_sampling import SMOTE
import urllib.request
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime


def download_dataset():
    """Download the Credit Card Fraud dataset if not present"""
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    dataset_path = "creditcard.csv"

    if not os.path.exists(dataset_path):
        print("Downloading Credit Card Fraud dataset...")
        try:
            urllib.request.urlretrieve(dataset_url, dataset_path)
            print("Dataset downloaded successfully.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            return None
    else:
        print("Dataset already exists.")

    return dataset_path


def load_and_explore_data(dataset_path):
    """Load and perform initial exploration of the dataset"""
    print("\n" + "=" * 50)
    print("LOADING AND EXPLORING DATASET")
    print("=" * 50)

    data = pd.read_csv(dataset_path)
    print(f"Dataset shape: {data.shape}")
    print(f"Missing values: {data.isnull().sum().sum()}")
    print(f"\nClass distribution:\n{data['Class'].value_counts()}")
    print(f"Fraud percentage: {data['Class'].mean() * 100:.4f}%")

    return data


def preprocess_data(data):
    """
    Preprocess data:
    - Drop Time (not useful for classification)
    - Scale Amount and V features
    - Train/Test split 80/20
    - Apply SMOTE to handle class imbalance
    """
    print("\n" + "=" * 50)
    print("PREPROCESSING DATA")
    print("=" * 50)

    # Features and labels
    X = data.drop(columns=['Class', 'Time'])
    y = data['Class']

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/Test split — CRITICAL: never train and test on same data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    print(f"Fraud in train: {y_train.sum()} | Fraud in test: {y_test.sum()}")

    # SMOTE — oversample minority class (fraud) in training data only
    print("\nApplying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE — Train size: {X_train_resampled.shape[0]}")
    print(f"Fraud samples after SMOTE: {y_train_resampled.sum()}")

    return X_train_resampled, X_test, y_train_resampled, y_test, scaler


def train_xgboost(X_train, y_train):
    """Train XGBoost classifier"""
    print("\n" + "=" * 50)
    print("TRAINING XGBOOST MODEL")
    print("=" * 50)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=1,   # balanced after SMOTE
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )

    model.fit(X_train, y_train)
    print("XGBoost training complete.")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate on held-out test set"""
    print("\n" + "=" * 50)
    print("EVALUATING MODEL ON TEST SET")
    print("=" * 50)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_proba)
    f1       = f1_score(y_test, y_pred)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return y_pred, y_proba, accuracy, roc_auc, f1


def save_model(model, scaler):
    """Save trained model and scaler as .pkl files for API use"""
    print("\n" + "=" * 50)
    print("SAVING MODEL")
    print("=" * 50)

    joblib.dump(model,  'fraud_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("fraud_model.pkl saved!")
    print("scaler.pkl saved!")


def create_visualizations(data, y_test, y_pred, y_proba):
    """Generate and save analysis plots"""
    print("\n" + "=" * 50)
    print("CREATING VISUALIZATIONS")
    print("=" * 50)

    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Credit Card Fraud Detection Analysis (XGBoost)', fontsize=16, fontweight='bold')

    # 1. Class distribution
    axes[0, 0].pie(
        data['Class'].value_counts(),
        labels=['Normal', 'Fraud'],
        autopct='%1.2f%%',
        startangle=90,
        colors=['#4C72B0', '#DD4444']
    )
    axes[0, 0].set_title('Class Distribution')

    # 2. Amount distribution by class
    axes[0, 1].hist(data[data['Class'] == 0]['Amount'], bins=50, alpha=0.7, label='Normal', color='blue')
    axes[0, 1].hist(data[data['Class'] == 1]['Amount'], bins=50, alpha=0.7, label='Fraud',  color='red')
    axes[0, 1].set_xlabel('Transaction Amount')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Transaction Amount Distribution')
    axes[0, 1].legend()
    axes[0, 1].set_yscale('log')

    # 3. Confusion Matrix on test set
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                xticklabels=['Legitimate', 'Fraud'],
                yticklabels=['Legitimate', 'Fraud'])
    axes[1, 0].set_title('Confusion Matrix (Test Set)')
    axes[1, 0].set_xlabel('Predicted')
    axes[1, 0].set_ylabel('Actual')

    # 4. Fraud probability distribution
    axes[1, 1].hist(y_proba[y_test == 0], bins=50, alpha=0.7, label='Legitimate', color='blue')
    axes[1, 1].hist(y_proba[y_test == 1], bins=50, alpha=0.7, label='Fraud',      color='red')
    axes[1, 1].set_xlabel('Predicted Fraud Probability')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Fraud Probability Distribution')
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig('fraud_detection_analysis.png', dpi=300, bbox_inches='tight')
    print("Saved: fraud_detection_analysis.png")
    plt.show()


def main():
    print("CREDIT CARD FRAUD DETECTION — XGBoost Pipeline")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Step 1: Download
    dataset_path = download_dataset()
    if dataset_path is None:
        print("Dataset download failed. Exiting.")
        return

    # Step 2: Load
    data = load_and_explore_data(dataset_path)

    # Step 3: Preprocess — split + SMOTE
    X_train, X_test, y_train, y_test, scaler = preprocess_data(data)

    # Step 4: Train XGBoost
    model = train_xgboost(X_train, y_train)

    # Step 5: Evaluate on test set
    y_pred, y_proba, accuracy, roc_auc, f1 = evaluate_model(model, X_test, y_test)

    # Step 6: Save model + scaler
    save_model(model, scaler)

    # Step 7: Visualise
    create_visualizations(data, y_test, y_pred, y_proba)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  Models   : fraud_model.pkl | scaler.pkl")
    print(f"Finished : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()