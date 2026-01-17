
# code.py (fixed) - Web/HTTP Attack Detection (URL/Request-based) using Machine Learning
# Usage:
#   Train:
#     python code.py train --data web_ids_50.csv --label_col label --text_col url --out web_ids.pkl
#   Predict:
#     python code.py predict --model web_ids.pkl --data new_requests.csv --text_col url --out predictions.csv
#   Evaluate:
#     python code.py eval --model web_ids.pkl --data web_ids_50.csv --label_col label --text_col url
#
# Dependencies:
#   pip install pandas scikit-learn joblib

import argparse
import re
import math
from typing import List, Optional

import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# -----------------------------
# Feature Engineering (Handcrafted)
# -----------------------------

SUSPICIOUS_KEYWORDS = [
    "select", "union", "insert", "update", "delete", "drop", "alter", "create", "truncate",
    "or 1=1", "and 1=1", "xp_cmdshell", "information_schema", "sleep(", "benchmark(",
    "<script", "javascript:", "onerror=", "onload=", "alert(",
    "../", "..\\", "%2e%2e", "%2f", "%5c", "etc/passwd", "win.ini",
    "cmd=", "powershell", "wget", "curl", "bash", "sh -c", "netcat", "nc ",
]

SQLI_PATTERNS = [
    r"(?i)\bunion\b\s+\bselect\b",
    r"(?i)\bor\b\s+1=1\b",
    r"(?i)\band\b\s+1=1\b",
    r"(?i)'\s*or\s*'1'='1",
    r"(?i)\"\s*or\s*\"1\"=\"1",
    r"(?i)\bsleep\s*\(",
    r"(?i)\bbenchmark\s*\(",
]

XSS_PATTERNS = [
    r"(?i)<\s*script",
    r"(?i)javascript\s*:",
    r"(?i)onerror\s*=",
    r"(?i)onload\s*=",
    r"(?i)alert\s*\(",
]

PATH_TRAVERSAL_PATTERNS = [
    r"\.\./",
    r"\.\.\\",
    r"(?i)%2e%2e",
    r"(?i)%2f",
    r"(?i)%5c",
    r"(?i)etc/passwd",
    r"(?i)win\.ini",
]

HEX_PATTERN = re.compile(r"(?i)%[0-9a-f]{2}")
BASE64ISH_PATTERN = re.compile(r"^[A-Za-z0-9+/=]+$")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    freq = {}
    for ch in s:
        freq[ch] = freq.get(ch, 0) + 1
    ent = 0.0
    length = len(s)
    for c in freq.values():
        p = c / length
        ent -= p * math.log2(p)
    return ent


def count_regex(patterns: List[str], text: str) -> int:
    total = 0
    for pat in patterns:
        if re.search(pat, text):
            total += 1
    return total


def extract_url_features(texts: List[str]) -> pd.DataFrame:
    rows = []
    for t in texts:
        if t is None:
            t = ""
        s = str(t)
        lower = s.lower()
        length = len(s)

        num_digits = sum(ch.isdigit() for ch in s)
        num_letters = sum(ch.isalpha() for ch in s)
        num_spaces = sum(ch.isspace() for ch in s)
        num_special = length - num_digits - num_letters - num_spaces

        special_chars = ["'", '"', "<", ">", ";", "=", "%", "/", "\\", "&", "?", "#", "(", ")", "{", "}", "|", ":"]
        special_counts = {f"cnt_{repr(ch)}": s.count(ch) for ch in special_chars}

        pct_encoded = len(HEX_PATTERN.findall(s))
        plus_count = s.count("+")
        at_count = s.count("@")

        num_slashes = s.count("/")
        num_dots = s.count(".")
        num_params = s.count("&")
        has_query = 1 if "?" in s else 0

        keyword_hits = 0
        for kw in SUSPICIOUS_KEYWORDS:
            if kw in lower:
                keyword_hits += 1

        sqli_hits = count_regex(SQLI_PATTERNS, s)
        xss_hits = count_regex(XSS_PATTERNS, s)
        traversal_hits = count_regex(PATH_TRAVERSAL_PATTERNS, s)

        ent = shannon_entropy(s)

        stripped = re.sub(r"[^A-Za-z0-9+/=]", "", s)
        base64ish = 1 if (len(stripped) >= 20 and BASE64ISH_PATTERN.match(stripped) is not None) else 0

        rows.append({
            "len": length,
            "num_digits": num_digits,
            "num_letters": num_letters,
            "num_special": num_special,
            "pct_encoded": pct_encoded,
            "plus_count": plus_count,
            "at_count": at_count,
            "num_slashes": num_slashes,
            "num_dots": num_dots,
            "num_params": num_params,
            "has_query": has_query,
            "keyword_hits": keyword_hits,
            "sqli_hits": sqli_hits,
            "xss_hits": xss_hits,
            "traversal_hits": traversal_hits,
            "entropy": ent,
            "base64ish": base64ish,
            **special_counts,
        })

    return pd.DataFrame(rows)


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Pickle-safe transformer for handcrafted URL features.
    Expects X to be a DataFrame with a column named self.text_col.
    """
    def __init__(self, text_col: str):
        self.text_col = text_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.Series):
            texts = X.fillna("").astype(str).tolist()
        else:
            Xdf = pd.DataFrame(X)
            if self.text_col in Xdf.columns:
                texts = Xdf[self.text_col].fillna("").astype(str).tolist()
            else:
                # If ColumnTransformer passes a 2D array with one column, take first column
                texts = pd.Series(Xdf.iloc[:, 0]).fillna("").astype(str).tolist()
        feats = extract_url_features(texts)
        return feats


# -----------------------------
# Label normalization
# -----------------------------

def normalize_label_series(y: pd.Series) -> pd.Series:
    y2 = y.copy()
    if y2.dtype == object:
        y2 = y2.astype(str).str.strip().str.lower()
        mapping = {
            "0": "0", "1": "1",
            "normal": "normal", "benign": "normal", "good": "normal",
            "attack": "attack", "malicious": "attack", "bad": "attack",
        }
        y2 = y2.map(lambda v: mapping.get(v, v))
    return y2


# -----------------------------
# Model pipeline
# -----------------------------

def build_pipeline(text_col: str) -> Pipeline:
    text_transformer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 3),
        min_df=1,               # small datasets
        max_features=50000,
        token_pattern=r"(?u)\b\w+\b",
    )

    numeric_transformer = Pipeline(steps=[
        ("feat", URLFeatureExtractor(text_col=text_col)),
        ("scale", StandardScaler(with_mean=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("txt", text_transformer, text_col),
            ("num", numeric_transformer, [text_col]),
        ],
        sparse_threshold=0.3,
    )

    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="liblinear",
    )

    return Pipeline(steps=[
        ("pre", preprocessor),
        ("clf", clf),
    ])


# -----------------------------
# Train / Predict / Eval
# -----------------------------

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("CSV is empty.")
    return df


def train(
    data_path: str,
    label_col: str,
    text_col: str,
    out_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    df = load_csv(data_path)

    if text_col not in df.columns:
        raise ValueError(f"Missing text_col '{text_col}' in CSV columns: {list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"Missing label_col '{label_col}' in CSV columns: {list(df.columns)}")

    X = df[[text_col]].copy()
    y = normalize_label_series(df[label_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    model = build_pipeline(text_col=text_col)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("=== Classification Report (Holdout) ===")
    print(classification_report(y_test, preds, zero_division=0))

    print("=== Confusion Matrix (Holdout) ===")
    labels = sorted(list(pd.Series(y).unique()))
    cm = confusion_matrix(y_test, preds, labels=labels)
    print("Labels:", labels)
    print(cm)

    joblib.dump(
        {
            "model": model,
            "text_col": text_col,
            "label_col": label_col,
            "labels_seen": labels,
        },
        out_path
    )
    print(f"Saved model to: {out_path}")


def predict(model_path: str, data_path: str, text_col: Optional[str], out_path: Optional[str]) -> None:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    trained_text_col = bundle["text_col"]

    df = load_csv(data_path)
    tc = text_col or trained_text_col

    if tc not in df.columns:
        raise ValueError(f"Missing text_col '{tc}' in CSV columns: {list(df.columns)}")

    X = df[[tc]].copy()
    preds = model.predict(X)

    out_df = df.copy()
    out_df["prediction"] = preds

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        out_df["prediction_confidence"] = proba.max(axis=1)

    if out_path:
        out_df.to_csv(out_path, index=False)
        print(f"Saved predictions to: {out_path}")
    else:
        cols = ["prediction"]
        if "prediction_confidence" in out_df.columns:
            cols.append("prediction_confidence")
        print(out_df[cols].head(20).to_string(index=False))


def evaluate(model_path: str, data_path: str, label_col: str, text_col: Optional[str]) -> None:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    trained_text_col = bundle["text_col"]

    df = load_csv(data_path)
    tc = text_col or trained_text_col

    if tc not in df.columns:
        raise ValueError(f"Missing text_col '{tc}' in CSV columns: {list(df.columns)}")
    if label_col not in df.columns:
        raise ValueError(f"Missing label_col '{label_col}' in CSV columns: {list(df.columns)}")

    X = df[[tc]].copy()
    y = normalize_label_series(df[label_col])

    preds = model.predict(X)

    print("=== Classification Report (Full Dataset) ===")
    print(classification_report(y, preds, zero_division=0))

    print("=== Confusion Matrix (Full Dataset) ===")
    labels = sorted(list(pd.Series(y).unique()))
    cm = confusion_matrix(y, preds, labels=labels)
    print("Labels:", labels)
    print(cm)


# -----------------------------
# CLI
# -----------------------------

def main():
    parser = argparse.ArgumentParser(prog="code.py", description="Web/HTTP IDS using ML (URL/Request detection)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train a model")
    p_train.add_argument("--data", required=True, help="Path to CSV dataset")
    p_train.add_argument("--label_col", required=True, help="Label column name")
    p_train.add_argument("--text_col", required=True, help="Text column name (url/request)")
    p_train.add_argument("--out", required=True, help="Output path for saved model (.pkl)")
    p_train.add_argument("--test_size", type=float, default=0.2, help="Holdout fraction (default 0.2)")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")

    p_pred = sub.add_parser("predict", help="Predict on new data")
    p_pred.add_argument("--model", required=True, help="Path to saved model (.pkl)")
    p_pred.add_argument("--data", required=True, help="Path to CSV with requests")
    p_pred.add_argument("--text_col", default=None, help="Text column name override")
    p_pred.add_argument("--out", default=None, help="Output CSV path for predictions")

    p_eval = sub.add_parser("eval", help="Evaluate a saved model on a labeled dataset")
    p_eval.add_argument("--model", required=True, help="Path to saved model (.pkl)")
    p_eval.add_argument("--data", required=True, help="Path to labeled CSV")
    p_eval.add_argument("--label_col", required=True, help="Label column name")
    p_eval.add_argument("--text_col", default=None, help="Text column name override")

    args = parser.parse_args()

    if args.cmd == "train":
        train(args.data, args.label_col, args.text_col, args.out, test_size=args.test_size, random_state=args.seed)
    elif args.cmd == "predict":
        predict(args.model, args.data, args.text_col, args.out)
    elif args.cmd == "eval":
        evaluate(args.model, args.data, args.label_col, args.text_col)
    else:
        raise SystemExit("Unknown command")


if __name__ == "__main__":
    main()
