from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    if df.shape[1] < 2:
        raise ValueError("The CSV must contain at least two columns")

    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].fillna("").astype(str)
    return df


def summarize_dataset(df: pd.DataFrame) -> dict:
    distribution = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0)
    metrics = {
        "rows": len(df),
        "ham": int(distribution.get("ham", 0)),
        "spam": int(distribution.get("spam", 0)),
        "distribution": pd.DataFrame({"count": distribution}),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )
    model = build_model(df)
    preds = model.predict(X_test)
    metrics_df = pd.DataFrame(
        {
            "metric": ["accuracy"],
            "value": [round(accuracy_score(y_test, preds), 4)],
        }
    )
    metrics["metrics"] = metrics_df
    return metrics


def build_model(df: pd.DataFrame):
    X = df["message"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("clf", MultinomialNB()),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_message(model, message: str):
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    confidence = max(probabilities)
    label = "spam" if prediction == "spam" else "ham"
    return label, float(confidence)
