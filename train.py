from sklearn.svm import LinearSVC
import pandas as pd
from pathlib import Path
import joblib

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB


# 1. Define data paths

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load TF-IDF matrices

X_train = load_npz(DATA_DIR / "X_train_tfidf.npz")
X_test = load_npz(DATA_DIR / "X_test_tfidf.npz")

# 3. Load labels

y_train = pd.read_csv(DATA_DIR / "y_train.csv")["label"]
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["label"]

print("WAHRIFY - MODEL TRAINING")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)




# 4. Initialize the model

model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    random_state=42
)

# 5. Train the model

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")




# 6. Make predictions

y_pred = model.predict(X_test)

# 7. Evaluate performance

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Fake", "Real"]
    )
)






# 8. Save the model

model_path = MODEL_DIR / "logistic_regression.pkl"

joblib.dump(model, model_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Location:", model_path)




# 9. Initialize Multinomial Naive Bayes

nb_model = MultinomialNB()

# 10. Train the model

print("\nTraining Multinomial Naive Bayes...")

nb_model.fit(X_train, y_train)

# 11. Make predictions

nb_predictions = nb_model.predict(X_test)

# 12. Evaluate performance

nb_accuracy = accuracy_score(y_test, nb_predictions)

print("\nMULTINOMIAL NAIVE BAYES RESULTS")
print("Accuracy:", round(nb_accuracy * 100, 2), "%")

print(classification_report(
    y_test,
    nb_predictions,
    target_names=["Fake", "Real"]
))

# 13. Save the model

joblib.dump(
    nb_model,
    MODEL_DIR / "naive_bayes.pkl"
)

print("Naive Bayes model saved!")





# 14. Initialize Linear SVM

svm_model = LinearSVC(
    C=1.0,
    max_iter=2000,
    random_state=42
)

# 15. Train the model

print("\nTraining Linear SVM...")

svm_model.fit(X_train, y_train)

# 16. Make predictions

svm_predictions = svm_model.predict(X_test)

# 17. Evaluate performance

svm_accuracy = accuracy_score(y_test, svm_predictions)

print("\nLINEAR SVM RESULTS")
print("Accuracy:", round(svm_accuracy * 100, 2), "%")

print(classification_report(
    y_test,
    svm_predictions,
    target_names=["Fake", "Real"]
))

# 18. Save the model

joblib.dump(
    svm_model,
    MODEL_DIR / "linear_svm.pkl"
)

print("Linear SVM model saved!")
