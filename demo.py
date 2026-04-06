"""
Quick Demo Script for Credit Card Fraud Detection

This script provides a simplified version of the fraud detection system
for quick testing and demonstration purposes.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
import urllib.request
import os

def quick_demo():
    """Quick demonstration of the fraud detection system"""
    print("🚀 QUICK FRAUD DETECTION DEMO")
    print("=" * 40)
    
    # Download dataset if needed
    dataset_path = "creditcard.csv"
    if not os.path.exists(dataset_path):
        print("📥 Downloading dataset...")
        url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
        urllib.request.urlretrieve(url, dataset_path)
        print("✅ Dataset downloaded!")
    
    # Load data
    print("📊 Loading data...")
    data = pd.read_csv(dataset_path)
    print(f"   Dataset shape: {data.shape}")
    print(f"   Fraud rate: {data['Class'].mean()*100:.2f}%")
    
    # Prepare features
    X = data.drop(columns=['Class', 'Time'])
    y = data['Class']
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    print("🤖 Training Isolation Forest...")
    model = IsolationForest(contamination=0.0017, random_state=42)
    model.fit(X_scaled)
    
    # Make predictions
    predictions = model.predict(X_scaled)
    y_pred = np.where(predictions == -1, 1, 0)
    
    # Evaluate
    accuracy = accuracy_score(y, y_pred)
    roc_auc = roc_auc_score(y, y_pred)
    
    print("\n📈 RESULTS:")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   ROC AUC: {roc_auc:.4f}")
    
    # Show fraud examples
    fraud_indices = np.where(y_pred == 1)[0]
    print(f"\n🔍 Found {len(fraud_indices)} suspicious transactions")
    
    if len(fraud_indices) > 0:
        print("\n💰 Sample suspicious transactions:")
        sample = data.iloc[fraud_indices[:3]][['Amount', 'Class']]
        for idx, row in sample.iterrows():
            status = "✅ ACTUAL FRAUD" if row['Class'] == 1 else "❌ FALSE ALARM"
            print(f"   Amount: ${row['Amount']:.2f} - {status}")
    
    print("\n🎉 Demo completed!")

if __name__ == "__main__":
    quick_demo()

