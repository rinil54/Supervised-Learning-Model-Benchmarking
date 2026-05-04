from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import cross_val_score
import pandas as pd

def evaluate_models(models, X_train, X_test, y_train, y_test):
    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        cv_score = cross_val_score(model, X_train, y_train, cv=5).mean()

        results.append({
            "Model": name,
            "Accuracy": acc,
            "CV Score": cv_score
        })

        print(f"\n{name}")
        print(results[-1:])
        print(classification_report(y_test, y_pred))

    return pd.DataFrame(results)