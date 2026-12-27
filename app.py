"""Movie Review Sentiment Analysis web app powered by TensorFlow/Keras and Streamlit."""

from __future__ import annotations

import html
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
import tensorflow as tf

# --- Constants & Paths ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "imdb_sentiment_model.keras"
VECTORIZER_PATH = BASE_DIR / "imdb_vectorizer.pkl"

GITHUB_USER = "priyanshu4487"
GITHUB_PROFILE_URL = f"https://github.com/{GITHUB_USER}"
GITHUB_REPO_URL = f"{GITHUB_PROFILE_URL}/movie-review-sentiment-analysis"

MAX_HISTORY_ITEMS = 20

SAMPLE_REVIEWS: dict[str, str] = {
    "👍 Positive Sample": (
        "An unforgettable film with brilliant performances, tight pacing, and a "
        "genuinely moving screenplay. The cinematography and soundtrack stayed "
        "with me long after the credits rolled. Easily one of the best movies "
        "I have watched this year."
    ),
    "👎 Negative Sample": (
        "A complete waste of time. The plot made no sense, the dialogue felt "
        "wooden, and the pacing dragged painfully from start to finish. Even "
        "the talented cast could not save such a dull and predictable script."
    ),
    "🤔 Mixed Sample": (
        "The visuals and background score were impressive, and a couple of scenes "
        "really stood out. However, the story became repetitive in the second "
        "half and the ending felt rushed and underwhelming."
    ),
}

# --- Page Config ---
st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered",
    initial_sidebar_state="expanded",
)

# --- Custom Styling (theme-friendly translucent colors) ---
st.markdown(
    """
    <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.16), rgba(16, 185, 129, 0.10));
            border: 1px solid rgba(148, 163, 184, 0.25);
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2rem;
            line-height: 1.2;
        }
        .main-header p {
            margin: 0;
            opacity: 0.85;
            font-size: 0.98rem;
        }
        .result-card {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin: 0.75rem 0 1rem 0;
        }
        .result-positive {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .result-negative {
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(239, 68, 68, 0.45);
        }
        .result-title {
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .result-subtitle {
            margin: 0;
            opacity: 0.88;
            font-size: 0.95rem;
        }
        .prob-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            font-weight: 600;
            margin-top: 0.65rem;
            margin-bottom: 0.2rem;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.22);
            overflow: hidden;
        }
        .prob-fill-pos {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #10b981, #34d399);
        }
        .prob-fill-neg {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #ef4444, #f87171);
        }
        .footer-note {
            text-align: center;
            font-size: 0.85rem;
            opacity: 0.78;
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(148, 163, 184, 0.22);
        }
        .meta-hint {
            font-size: 0.82rem;
            opacity: 0.72;
            margin-top: -0.5rem;
            margin-bottom: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Resource Loading ---
@st.cache_resource(show_spinner="Loading sentiment model...")
def load_model(model_path: str) -> tf.keras.Model:
    """Load and cache the trained Keras BiLSTM model."""
    return tf.keras.models.load_model(model_path)


@st.cache_resource(show_spinner="Loading text vectorizer...")
def load_vectorizer(vectorizer_path: str) -> Any:
    """Load and cache the pickled TensorFlow TextVectorization layer."""
    with open(vectorizer_path, "rb") as file:
        return pickle.load(file)


# --- Prediction Helpers ---
def get_sentiment_strength(confidence: float) -> str:
    """Map prediction confidence (0.5 to 1.0) to a readable strength label."""
    if confidence >= 0.85:
        return "Strong"
    if confidence >= 0.65:
        return "Moderate"
    return "Borderline"


def predict_sentiment(
    review: str,
    model: tf.keras.Model,
    vectorizer: Any,
    threshold: float,
) -> dict[str, Any]:
    """Run vectorization and BiLSTM inference on a single movie review."""
    review_vector = vectorizer(tf.constant([review]))
    prediction = model.predict(review_vector, verbose=0)
    pos_score = float(prediction[0][0])
    neg_score = 1.0 - pos_score

    is_positive = pos_score >= threshold
    label = "Positive" if is_positive else "Negative"
    confidence = pos_score if is_positive else neg_score

    return {
        "label": label,
        "is_positive": is_positive,
        "pos_score": pos_score,
        "neg_score": neg_score,
        "confidence": confidence,
        "strength": get_sentiment_strength(confidence),
    }


def render_result_card(result: dict[str, Any], threshold: float) -> None:
    """Render a styled prediction card with probability breakdown bars."""
    is_pos = result["is_positive"]
    card_class = "result-positive" if is_pos else "result-negative"
    emoji = "✅" if is_pos else "❌"
    title = html.escape(f"{emoji} {result['label']} Review")
    strength = html.escape(result["strength"])
    pos_pct = result["pos_score"] * 100
    neg_pct = result["neg_score"] * 100
    conf_pct = result["confidence"] * 100

    st.markdown(
        f"""
        <div class="result-card {card_class}">
            <div class="result-title">{title}</div>
            <p class="result-subtitle">
                Confidence: <strong>{conf_pct:.1f}%</strong> &nbsp;|&nbsp;
                Strength: <strong>{strength}</strong> &nbsp;|&nbsp;
                Threshold: <strong>{threshold:.2f}</strong>
            </p>
            <div class="prob-label">
                <span>Positive</span>
                <span>{pos_pct:.1f}%</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill-pos" style="width: {pos_pct:.2f}%;"></div>
            </div>
            <div class="prob-label">
                <span>Negative</span>
                <span>{neg_pct:.1f}%</span>
            </div>
            <div class="prob-track">
                <div class="prob-fill-neg" style="width: {neg_pct:.2f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Class", result["label"])
    col2.metric("Confidence", f"{conf_pct:.1f}%")
    col3.metric("Raw Positivity Score", f"{result['pos_score']:.4f}")


# --- Session State Callbacks ---
def set_sample_review(text: str) -> None:
    st.session_state["review_input"] = text


def clear_review() -> None:
    st.session_state["review_input"] = ""


def clear_history() -> None:
    st.session_state["history"] = []


def init_session_state() -> None:
    st.session_state.setdefault("review_input", "")
    st.session_state.setdefault("history", [])


# --- Sidebar ---
def render_sidebar() -> float:
    with st.sidebar:
        st.header("⚙️ Settings")
        threshold = st.slider(
            "Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help=(
                "Reviews with a raw positivity score greater than or equal to "
                "this threshold are classified as Positive."
            ),
        )

        st.divider()
        st.subheader("📊 Session Summary")
        history: list[dict[str, Any]] = st.session_state["history"]
        total = len(history)
        pos_count = sum(1 for item in history if item["Sentiment"] == "Positive")
        neg_count = total - pos_count

        c1, c2, c3 = st.columns(3)
        c1.metric("Total", total)
        c2.metric("Pos", pos_count)
        c3.metric("Neg", neg_count)

        st.divider()
        st.subheader("🧠 Model Details")
        st.markdown(
            """
            - **Architecture:** Embedding + BiLSTM
            - **Sequence Length:** 200 tokens
            - **Vocabulary Size:** 10,000 words
            - **Embedding Dim:** 64
            - **BiLSTM Units:** 32 (64 concat)
            - **Regularization:** Dropout (0.3)
            - **Classifier:** Dense(16, ReLU) → Dense(1, Sigmoid)
            - **Reported Test Accuracy:** 86.59%
            """
        )

        st.divider()
        st.subheader("👨‍💻 Developer")
        st.markdown(
            f"**[@{GITHUB_USER}]({GITHUB_PROFILE_URL})**  \n"
            f"[View Source Code on GitHub]({GITHUB_REPO_URL})"
        )

    return threshold


# --- Main App ---
def main() -> None:
    init_session_state()
    threshold = render_sidebar()

    st.markdown(
        """
        <div class="main-header">
            <h1>🎬 Movie Review Sentiment Analyzer</h1>
            <p>
                Analyze IMDb-style movie reviews in real time using a
                <strong>Bidirectional LSTM</strong> deep learning model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: `{MODEL_PATH.name}`")
        st.info("Place the trained `.keras` model file in the same folder as `app.py`.")
        return

    if not VECTORIZER_PATH.exists():
        st.error(f"Vectorizer file not found: `{VECTORIZER_PATH.name}`")
        st.info("Place the pickled vectorizer file in the same folder as `app.py`.")
        return

    try:
        model = load_model(str(MODEL_PATH))
        vectorizer = load_vectorizer(str(VECTORIZER_PATH))
    except Exception as exc:
        st.error("Failed to load the model or text vectorizer.")
        st.exception(exc)
        return

    # Quick sample buttons
    st.markdown("**Try a sample review:**")
    sample_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (label, text) in zip(sample_cols, SAMPLE_REVIEWS.items()):
        col.button(
            label,
            key=f"sample_{label}",
            on_click=set_sample_review,
            args=(text,),
            use_container_width=True,
        )

    review = st.text_area(
        "Enter your movie review:",
        key="review_input",
        height=160,
        placeholder="Type or paste a movie review here (e.g., 'The cinematography was stunning and the story kept me hooked...')",
    )

    word_count = len(review.split())
    char_count = len(review)
    st.markdown(
        f'<div class="meta-hint">Words: {word_count} &nbsp;|&nbsp; Characters: {char_count}</div>',
        unsafe_allow_html=True,
    )

    btn_col1, btn_col2 = st.columns([3, 1])
    analyze_clicked = btn_col1.button(
        "🔍 Analyze Sentiment",
        type="primary",
        use_container_width=True,
    )
    btn_col2.button(
        "🗑️ Clear",
        on_click=clear_review,
        use_container_width=True,
    )

    if analyze_clicked:
        cleaned_review = review.strip()
        if not cleaned_review:
            st.warning("Please enter a movie review before analyzing.")
        else:
            if word_count < 5:
                st.info(
                    "Short reviews carry less context — results are usually more reliable with a full sentence or two."
                )
            try:
                with st.spinner("Analyzing review sentiment..."):
                    result = predict_sentiment(cleaned_review, model, vectorizer, threshold)

                render_result_card(result, threshold)

                snippet = (
                    cleaned_review[:90] + "..."
                    if len(cleaned_review) > 90
                    else cleaned_review
                )
                entry = {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Review": snippet,
                    "Sentiment": result["label"],
                    "Confidence": f"{result['confidence'] * 100:.1f}%",
                    "Score": f"{result['pos_score']:.4f}",
                }
                st.session_state["history"] = [entry, *st.session_state["history"]][:MAX_HISTORY_ITEMS]
            except Exception as exc:
                st.error("Something went wrong while predicting sentiment.")
                st.exception(exc)

    # Prediction history
    history: list[dict[str, Any]] = st.session_state["history"]
    if history:
        st.divider()
        with st.expander(f"🕒 Recent Predictions ({len(history)})", expanded=False):
            st.dataframe(history, use_container_width=True, hide_index=True)
            st.button("Clear History", on_click=clear_history)

    st.markdown(
        f"""
        <div class="footer-note">
            Built with TensorFlow, Keras &amp; Streamlit by
            <a href="{GITHUB_PROFILE_URL}" target="_blank">@{GITHUB_USER}</a>
            &nbsp;&bull;&nbsp;
            <a href="{GITHUB_REPO_URL}" target="_blank">GitHub Repository</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
