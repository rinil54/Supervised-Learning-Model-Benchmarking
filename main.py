from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import get_models
from src.evaluation import evaluate_models
from src.tuning import tune_random_forest
import joblib

import os

print(os.getcwd())  # where Python is running
print(os.path.exists("data/UCI_Credit_Card.csv"))

# Load data
df = load_data("data/UCI_Credit_Card.csv")

# Preprocess
X_train, X_test, y_train, y_test = preprocess_data(df)

# Train models
models = get_models()
results = evaluate_models(models, X_train, X_test, y_train, y_test)

# Save metrics
results.to_csv("outputs/metrics.csv", index=False)

# Hyperparameter tuning
best_model, params = tune_random_forest(X_train, y_train)

print("Best Params:", params)

# Save best model
joblib.dump(best_model, "outputs/best_model.pkl")