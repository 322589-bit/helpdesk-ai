import io
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

CSV_PATH = Path(__file__).parent / "tickets.csv"
EXPECTED_CATEGORIES = ["Technology", "Billing", "Account Access"]
EXAMPLES = [
    "My laptop gets extremely slow and then shuts down by itself.",
    "I see a charge on my invoice that I do not understand.",
    "I cannot log in because my password is not accepted.",
]
DISCLAIMER = (
    "Classroom prototype trained on fictional examples. Predictions may be "
    "incorrect. Unrelated requests may still receive a category."
)


def parse_csv(csv_text):
    """Turn the CSV text into a DataFrame. Raises ValueError with a friendly message."""
    try:
        df = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        raise ValueError("The CSV file could not be read. Please check its formatting.")

    df.columns = [str(col).strip() for col in df.columns]
    if "request" not in df.columns or "category" not in df.columns:
        raise ValueError("The CSV file must contain the columns 'request' and 'category'.")

    df = df[["request", "category"]].copy()
    df["request"] = df["request"].str.strip()
    df["category"] = df["category"].str.strip()

    if (df["request"] == "").any() or (df["category"] == "").any():
        raise ValueError("The CSV file has missing or blank values in 'request' or 'category'.")

    if len(df) != 90:
        raise ValueError(f"The CSV file must contain exactly 90 requests, but it has {len(df)}.")

    counts = df["category"].value_counts()
    if set(counts.index) != set(EXPECTED_CATEGORIES) or any(
        counts.get(cat, 0) != 30 for cat in EXPECTED_CATEGORIES
    ):
        raise ValueError(
            "The CSV file must contain exactly 30 Technology, 30 Billing, "
            "and 30 Account Access requests."
        )

    return df


@st.cache_resource(show_spinner="Training the model...")
def train_and_evaluate(csv_text):
    """Train on 80% of the data and evaluate on the held-out 20%.
    The CSV contents are the cache input, so changes to the file trigger retraining."""
    df = parse_csv(csv_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["request"],
        df["category"],
        test_size=0.2,
        stratify=df["category"],
        random_state=42,
    )

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))
    return model, accuracy, len(X_test)


st.set_page_config(page_title="HelpDesk AI", page_icon="🎧", layout="centered")

st.title("HelpDesk AI")
st.write(
    "HelpDesk AI is a small beginner project that sorts a support request into one of "
    "three categories: **Technology**, **Billing**, or **Account Access**. "
    "Type a request below and the app will predict which category it belongs to."
)
st.info(DISCLAIMER)

# ---- Load and validate the data ----
if not CSV_PATH.exists():
    st.error(
        "The file tickets.csv was not found. Please place it in the same folder "
        "as app.py and refresh the page."
    )
    st.stop()

try:
    csv_text = CSV_PATH.read_text(encoding="utf-8")
    df = parse_csv(csv_text)
except (ValueError, UnicodeDecodeError) as error:
    st.error(f"There is a problem with tickets.csv: {error}")
    st.stop()

model, accuracy, n_test = train_and_evaluate(csv_text)

# ---- Classifier ----
st.divider()
st.header("Classify a Request")

user_request = st.text_area(
    "Enter a support request:",
    height=200,
    placeholder="Example: I was charged twice this month.",
)

if st.button("Classify Request", type="primary"):
    if not user_request.strip():
        st.warning("Please type a support request before clicking Classify Request.")
    else:
        prediction = model.predict([user_request.strip()])[0]
        st.subheader("Predicted Category")
        st.success(f"## {prediction}")

# ---- Examples ----
st.divider()
st.header("Example Requests")
st.write("Copy one of these into the text box to try it:")
for example in EXAMPLES:
    st.markdown(f"- {example}")

# ---- How it works ----
st.divider()
st.header("How It Works")
st.markdown(
    """
1. The app reads 90 fictional support requests from `tickets.csv`.
2. It splits them into a training set (80%) and a test set (20%).
3. **TF-IDF** turns each request into numbers based on the words it uses.
4. **Logistic regression** learns which words go with which category, using only the training set.
5. When you click the button, your request is converted the same way and the model predicts a category.
"""
)

# ---- Dataset and performance ----
st.divider()
st.header("Dataset and Model Performance")

counts = df["category"].value_counts()
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total requests", len(df))
col2.metric("Technology", int(counts["Technology"]))
col3.metric("Billing", int(counts["Billing"]))
col4.metric("Account Access", int(counts["Account Access"]))

col5, col6 = st.columns(2)
col5.metric("Test accuracy", f"{accuracy:.1%}")
col6.metric("Test examples", n_test)

st.write(
    "Test accuracy shows how often the model was correct on the held-out test examples, "
    "which are fictional data. It does **not** tell you how confident or correct the model "
    "is for any single prediction you make."
)