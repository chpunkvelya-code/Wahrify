from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)




# 1. Define paths

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

# 2. Load test data

X_test = load_npz(DATA_DIR / "X_test_tfidf.npz")

y_test = pd.read_csv(DATA_DIR / "y_test.csv")["label"]

print("Test data loaded successfully!")
print("Test samples:", X_test.shape[0])



# 3. Load models

models = {
    "Logistic Regression": joblib.load(
        MODEL_DIR / "logistic_regression.pkl"
    ),

    "Naive Bayes": joblib.load(
        MODEL_DIR / "naive_bayes.pkl"
    ),

    "Linear SVM": joblib.load(
        MODEL_DIR / "linear_svm.pkl"
    )
}

print("\nAll models loaded successfully!")




# 4. Evaluate each model

results = []

for model_name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    print(f"\nEvaluated: {model_name}")




# 5. Create comparison table

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1-score",
    ascending=False
)

# Save model performance metrics
metrics_path = Path("data/processed/model_metrics.csv")

results_df.to_csv(
    metrics_path,
    index=False
)

print("\nMODEL METRICS SAVED SUCCESSFULLY!")
print("Location:", metrics_path)

print("\n" + "=" * 60)
print("WAHRIFY - MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1-score": "{:.4f}".format
        }
    )
)




# 6. Select the best model

best_model = results_df.iloc[0]

print("\nBEST MODEL:", best_model["Model"])
print("F1-score:", round(best_model["F1-score"], 4))




# 7. Visualize model performance

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

results_melted = results_df.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=results_melted,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Wahrify - Machine Learning Model Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)

plt.legend(title="Evaluation Metrics")
plt.tight_layout()

# Save chart

chart_path = Path("data/processed/model_comparison.png")

plt.savefig(chart_path, dpi=300)

plt.show()

print("\nChart saved successfully:", chart_path)



# 8. Create confusion matrix for the best model

best_model_name = results_df.iloc[0]["Model"]
best_model_object = models[best_model_name]

best_predictions = best_model_object.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fake", "Real"],
    yticklabels=["Fake", "Real"]
)

plt.title(f"Wahrify - Confusion Matrix ({best_model_name})")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    "data/processed/confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")
