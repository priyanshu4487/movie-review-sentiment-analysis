"""Movie Review Sentiment Analysis web app powered by TensorFlow/Keras and Streamlit."""

from __future__ import annotations

import html
import io
import json
import pickle
import re
import string
import zipfile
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
        .result-neutral {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .result-unknown {
            background: rgba(99, 102, 241, 0.10);
            border: 1px solid rgba(99, 102, 241, 0.40);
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


def _load_vectorizer_from_embedded_archive(raw_bytes: bytes) -> Any:
    """Rebuild TextVectorization from the Keras archive embedded inside the pickle.

    Works around a Keras 3.16+ reload issue where ``splitlines()`` splits Unicode
    line-break characters (e.g. ``U+0085``) inside ``assets/vocabulary.txt`` into
    duplicate empty tokens. Splitting strictly on ``\\n`` preserves the exact
    10,000-token index mapping used during training.
    """
    zip_start = raw_bytes.find(b"PK\x03\x04")
    eocd_start = raw_bytes.rfind(b"PK\x05\x06")
    if zip_start == -1 or eocd_start == -1:
        raise ValueError("Embedded Keras archive not found inside vectorizer pickle.")

    comment_len = int.from_bytes(raw_bytes[eocd_start + 20 : eocd_start + 22], "little")
    archive_bytes = raw_bytes[zip_start : eocd_start + 22 + comment_len]

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        config = json.loads(archive.read("config.json").decode("utf-8"))["config"]
        vocabulary = archive.read("assets/vocabulary.txt").decode("utf-8").split("\n")

    if vocabulary and vocabulary[-1] == "":
        vocabulary = vocabulary[:-1]

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=config.get("max_tokens"),
        standardize=config.get("standardize"),
        split=config.get("split"),
        ngrams=config.get("ngrams"),
        output_mode=config.get("output_mode"),
        output_sequence_length=config.get("output_sequence_length"),
        pad_to_max_tokens=config.get("pad_to_max_tokens", False),
        encoding=config.get("encoding", "utf-8"),
    )
    vectorizer.set_vocabulary(vocabulary)
    return vectorizer


@st.cache_resource(show_spinner="Loading text vectorizer...")
def load_vectorizer(vectorizer_path: str) -> Any:
    """Load and cache the pickled TensorFlow TextVectorization layer."""
    raw_bytes = Path(vectorizer_path).read_bytes()
    try:
        return pickle.loads(raw_bytes)
    except ValueError as exc:
        if "repeated term" not in str(exc):
            raise
        return _load_vectorizer_from_embedded_archive(raw_bytes)


# --- Prediction Helpers ---
def get_sentiment_strength(confidence: float) -> str:
    """Map prediction confidence (0.5 to 1.0) to a readable strength label."""
    if confidence >= 0.85:
        return "Strong"
    if confidence >= 0.65:
        return "Moderate"
    return "Borderline"


PUNCT_STRIP_TABLE = str.maketrans("", "", string.punctuation)
URL_PATTERN = re.compile(r"^https?://\S+$", re.IGNORECASE)
IMDB_TITLE_PATTERN = re.compile(r"imdb\.com/title/(tt\d+)", re.IGNORECASE)


def detect_url_info(text: str) -> dict[str, str] | None:
    """Detect when a user pastes a URL (especially an IMDb title/reviews link)."""
    stripped = text.strip()
    if not URL_PATTERN.match(stripped):
        return None
    imdb_match = IMDB_TITLE_PATTERN.search(stripped)
    return {
        "url": stripped,
        "imdb_id": imdb_match.group(1) if imdb_match else "",
    }


def analyze_tokens(review: str, vectorizer: Any) -> dict[str, Any]:
    """Compute token coverage and out-of-vocabulary words for model insight."""
    cleaned_text = review.lower().translate(PUNCT_STRIP_TABLE)
    decoded_tokens = cleaned_text.split()

    review_vector = vectorizer(tf.constant([review]))
    token_ids = review_vector[0].numpy().tolist()
    non_pad_ids = [tid for tid in token_ids if tid != 0]

    known_count = sum(1 for tid in non_pad_ids if tid != 1)
    unk_count = sum(1 for tid in non_pad_ids if tid == 1)
    seq_total = len(non_pad_ids)

    # Identify which words mapped to [UNK] (within the 200-token window)
    oov_words: list[str] = []
    seen_oov: set[str] = set()
    for word, tid in zip(decoded_tokens[: len(non_pad_ids)], non_pad_ids):
        if tid == 1 and word not in seen_oov:
            seen_oov.add(word)
            oov_words.append(word)

    coverage = (known_count / seq_total * 100.0) if seq_total > 0 else 0.0
    return {
        "review_vector": review_vector,
        "total_words_in_text": len(decoded_tokens),
        "seq_total": seq_total,
        "known_count": known_count,
        "unk_count": unk_count,
        "coverage": coverage,
        "oov_words": oov_words,
        "truncated": len(decoded_tokens) > len(token_ids),
    }


def predict_sentiment(
    review: str,
    model: tf.keras.Model,
    vectorizer: Any,
    threshold: float,
    neutral_margin: float = 0.10,
) -> dict[str, Any]:
    """Run vectorization, coverage analysis, and BiLSTM inference on a review."""
    url_info = detect_url_info(review)
    if url_info is not None:
        return {
            "label": "URL Detected",
            "status": "url",
            "pos_score": None,
            "neg_score": None,
            "confidence": None,
            "strength": "Paste review text instead",
            "url_info": url_info,
        }

    token_info = analyze_tokens(review, vectorizer)

    if token_info["known_count"] == 0:
        return {
            "label": "Unclear",
            "status": "unknown",
            "pos_score": None,
            "neg_score": None,
            "confidence": None,
            "strength": "Insufficient context",
            "token_info": token_info,
        }

    prediction = model.predict(token_info["review_vector"], verbose=0)
    pos_score = float(prediction[0][0])
    neg_score = 1.0 - pos_score

    low_cut = max(0.0, threshold - neutral_margin)
    high_cut = min(1.0, threshold + neutral_margin)

    if neutral_margin > 0 and low_cut <= pos_score <= high_cut:
        label = "Neutral / Mixed"
        status = "neutral"
        confidence = max(pos_score, neg_score)
        strength = "Borderline"
    elif pos_score >= threshold:
        label = "Positive"
        status = "positive"
        confidence = pos_score
        strength = get_sentiment_strength(confidence)
    else:
        label = "Negative"
        status = "negative"
        confidence = neg_score
        strength = get_sentiment_strength(confidence)

    return {
        "label": label,
        "status": status,
        "pos_score": pos_score,
        "neg_score": neg_score,
        "confidence": confidence,
        "strength": strength,
        "low_cut": low_cut,
        "high_cut": high_cut,
        "token_info": token_info,
    }


def render_token_insight(token_info: dict[str, Any]) -> None:
    """Display vocabulary coverage and unrecognized words inside an expander."""
    known = token_info["known_count"]
    total = token_info["seq_total"]
    coverage = token_info["coverage"]
    oov_words = token_info["oov_words"]

    with st.expander(f"🔎 Model Insight — Known words: {known}/{total} ({coverage:.0f}%)", expanded=False):
        st.caption(
            "The model maps each word to its 10,000-word IMDb vocabulary (max 200 tokens per review). "
            "Unknown words are treated as `[UNK]`."
        )
        if token_info["truncated"]:
            st.info(
                f"Review had {token_info['total_words_in_text']} words; only the first 200 tokens were analyzed."
            )
        if oov_words:
            preview = ", ".join(f"`{w}`" for w in oov_words[:20])
            extra = f" *(+{len(oov_words) - 20} more)*" if len(oov_words) > 20 else ""
            st.markdown(f"**Not in vocabulary (`[UNK]`):** {preview}{extra}")
        else:
            st.markdown("**All words in the analyzed review were recognized by the model.**")


def render_result_card(result: dict[str, Any], threshold: float) -> None:
    """Render a styled prediction card with probability breakdown bars."""
    status = result["status"]

    if status == "url":
        url_info = result["url_info"]
        imdb_id = url_info["imdb_id"]
        heading = "🔗 IMDb Link Detected" if imdb_id else "🔗 Website Link Detected"
        detail = (
            f"Detected IMDb title <strong>{html.escape(imdb_id)}</strong>. "
            if imdb_id
            else ""
        )
        st.markdown(
            f"""
            <div class="result-card result-unknown">
                <div class="result-title">{heading}</div>
                <p class="result-subtitle">
                    {detail}This app analyzes <strong>review text</strong>, not webpage URLs.
                    IMDb restricts automated scraping of review pages, so open the link below,
                    copy a review paragraph, and paste the text here to analyze its sentiment.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.link_button("↗️ Open Link in Browser", url_info["url"])
        with st.expander("How to analyze a review from IMDb", expanded=True):
            st.markdown(
                f"""
                1. Click **Open Link in Browser** (or visit `{url_info['url']}`).
                2. Copy the **actual review text** written by a viewer.
                3. Paste that review text into the box above and click **Analyze Sentiment**.
                """
            )
        return

    if status == "unknown":
        st.markdown(
            """
            <div class="result-card result-unknown">
                <div class="result-title">ℹ️ Not Enough Review Text</div>
                <p class="result-subtitle">
                    None of the words entered were found in the model's 10,000-word vocabulary.
                    This usually happens when entering only a <strong>movie title</strong> (like
                    <em>"Interstellar"</em>) or uncommon words. Please enter a review describing
                    what you liked or disliked about the movie.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_token_insight(result["token_info"])
        return

    if status == "positive":
        card_class = "result-positive"
        emoji = "✅"
        heading = f"{emoji} Positive Review"
    elif status == "negative":
        card_class = "result-negative"
        emoji = "❌"
        heading = f"{emoji} Negative Review"
    else:
        card_class = "result-neutral"
        emoji = "🤔"
        heading = f"{emoji} Neutral / Uncertain Review"

    title = html.escape(heading)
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

    if status == "neutral":
        st.caption(
            f"Raw score `{result['pos_score']:.4f}` falls inside the neutral zone "
            f"(`{result['low_cut']:.2f}` – `{result['high_cut']:.2f}`), so the review appears mixed or borderline."
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Class", result["label"])
    col2.metric("Confidence", f"{conf_pct:.1f}%")
    col3.metric("Raw Positivity Score", f"{result['pos_score']:.4f}")

    render_token_insight(result["token_info"])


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
def render_sidebar() -> tuple[float, float]:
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
        neutral_margin = st.slider(
            "Neutral / Uncertain Zone (±)",
            min_value=0.00,
            max_value=0.25,
            value=0.10,
            step=0.05,
            help=(
                "Scores within this margin around the threshold are labeled "
                "Neutral / Mixed instead of forcing Positive or Negative. Set to 0 to disable."
            ),
        )

        st.divider()
        st.subheader("📊 Session Summary")
        history: list[dict[str, Any]] = st.session_state["history"]
        total = len(history)
        pos_count = sum(1 for item in history if item["Sentiment"] == "Positive")
        neg_count = sum(1 for item in history if item["Sentiment"] == "Negative")
        neu_count = total - pos_count - neg_count

        c1, c2, c3 = st.columns(3)
        c1.metric("Pos", pos_count)
        c2.metric("Neu", neu_count)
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

    return threshold, neutral_margin


# --- Main App ---
def main() -> None:
    init_session_state()
    threshold, neutral_margin = render_sidebar()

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
        placeholder="Type or paste actual movie review text here — not a movie title or URL (e.g., 'The cinematography was stunning and the story kept me hooked...')",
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
                    result = predict_sentiment(
                        cleaned_review, model, vectorizer, threshold, neutral_margin
                    )

                render_result_card(result, threshold)

                if result["status"] not in ("unknown", "url"):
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
