# Credit Card Fraud Detection using Isolation Forest

## Project Overview

This project implements an **anomaly detection system** for identifying fraudulent credit card transactions using the **Isolation Forest** algorithm. The system is designed to detect suspicious patterns in transaction data without requiring labeled fraud examples, making it particularly useful for real-world scenarios where fraud labels are scarce.

## Key Features

- **Unsupervised Learning**: Uses Isolation Forest for anomaly detection without requiring labeled fraud data
- **Automatic Dataset Download**: Downloads the Credit Card Fraud Detection dataset automatically
- **Comprehensive Analysis**: Includes data exploration, preprocessing, model training, and evaluation
- **Visualization**: Generates detailed plots and analysis charts
- **Performance Metrics**: Provides accuracy, ROC-AUC, precision, recall, and confusion matrix

## Dataset

The project uses the popular **Credit Card Fraud Detection** dataset, which contains:
- **284,807 transactions** with 31 features
- **492 fraudulent transactions** (0.172% of total)
- Features are anonymized (V1-V28) due to privacy concerns
- Includes transaction amount and time information

## Algorithm: Isolation Forest

**Isolation Forest** is an unsupervised anomaly detection algorithm that:
- Works by isolating anomalies instead of profiling normal data points
- Uses random partitioning to create isolation trees
- Anomalies are easier to isolate and require fewer splits
- Effective for high-dimensional data with many irrelevant features

### Key Parameters:
- `n_estimators=100`: Number of isolation trees
- `contamination=0.0017`: Expected proportion of anomalies (matches dataset fraud rate)
- `random_state=42`: For reproducible results

## Installation

1. **Clone or download** this project to your local machine
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start
```bash
python fraud_detection.py
```

### What the Script Does

1. **Downloads** the dataset automatically (if not present)
2. **Explores** the data structure and class distribution
3. **Preprocesses** features using StandardScaler
4. **Trains** the Isolation Forest model
5. **Evaluates** performance using multiple metrics
6. **Analyzes** fraud predictions and provides examples
7. **Creates** comprehensive visualizations

### Expected Output

The script will display:
- Dataset information and statistics
- Model training progress
- Performance metrics (Accuracy, ROC-AUC, Classification Report)
- Confusion matrix
- Sample fraud transactions
- Visualization plots saved as `fraud_detection_analysis.png`

## Results Interpretation

### Performance Metrics
- **Accuracy**: Overall correctness of predictions
- **ROC-AUC**: Area under the ROC curve (higher is better)
- **Precision**: Of predicted frauds, how many were actually fraud
- **Recall**: Of actual frauds, how many were correctly identified

### Confusion Matrix
- **True Positives**: Correctly identified frauds
- **False Positives**: Normal transactions flagged as fraud
- **True Negatives**: Correctly identified normal transactions
- **False Negatives**: Missed fraud transactions

## Visualizations

The script generates a comprehensive analysis plot with:
1. **Class Distribution**: Pie chart showing normal vs fraud proportions
2. **Amount Distribution**: Histogram of transaction amounts by class
3. **Confusion Matrix**: Heatmap of prediction accuracy
4. **Time vs Amount**: Scatter plot highlighting predicted frauds

## Technical Details

### Data Preprocessing
- **Feature Scaling**: StandardScaler applied to V1-V28 features
- **Time Feature**: Excluded from model (not useful for anomaly detection)
- **Amount Feature**: Included and scaled

### Model Configuration
```python
IsolationForest(
    n_estimators=100,      # Number of trees
    contamination=0.0017,  # Expected anomaly rate
    random_state=42,       # Reproducibility
    n_jobs=-1             # Use all CPU cores
)
```

## Limitations and Considerations

1. **Imbalanced Data**: The dataset is highly imbalanced (0.172% fraud)
2. **Feature Anonymization**: Original features are anonymized, limiting interpretability
3. **Unsupervised Nature**: No ground truth labels used during training
4. **Contamination Rate**: Must be tuned based on expected fraud rate

## Extending the Project

### Potential Improvements
1. **Feature Engineering**: Create new features from existing ones
2. **Ensemble Methods**: Combine multiple anomaly detection algorithms
3. **Real-time Detection**: Implement streaming data processing
4. **Threshold Tuning**: Optimize decision threshold for better performance
5. **Cross-validation**: Implement proper train/test splits

### Alternative Algorithms
- **One-Class SVM**
- **Local Outlier Factor (LOF)**
- **Elliptic Envelope**
- **DBSCAN**

## File Structure

```
Credit_card_Fraud/
├── fraud_detection.py      # Main script
├── requirements.txt        # Dependencies
├── README.md              # This file
├── creditcard.csv         # Dataset (downloaded automatically)
└── fraud_detection_analysis.png  # Generated visualization
```

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **matplotlib**: Plotting and visualization
- **seaborn**: Statistical data visualization
- **urllib3**: HTTP library for dataset download

## License

This project is for educational and research purposes. Please ensure you comply with the dataset's terms of use.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this project.

---

**Note**: This is an educational project demonstrating anomaly detection techniques. For production use, additional considerations such as model validation, monitoring, and security measures would be necessary.

