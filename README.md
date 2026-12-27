# Movie Review Sentiment Analysis 🎬

![Python](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-BiLSTM-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-priyanshu4487-181717?logo=github&logoColor=white)

An interactive **Natural Language Processing (NLP)** and **Deep Learning** web application that classifies IMDb movie reviews as **Positive** or **Negative** using a trained **Bidirectional LSTM (BiLSTM)** neural network built with TensorFlow/Keras and deployed via Streamlit.

**Repository:** [github.com/priyanshu4487/movie-review-sentiment-analysis](https://github.com/priyanshu4487/movie-review-sentiment-analysis)

---

## 📌 How It Works

```mermaid
flowchart LR
    A["User Movie Review"] --> B["TextVectorization<br/>(imdb_vectorizer.pkl)"]
    B --> C["Embedding Layer<br/>(10,000 × 64)"]
    C --> D["Bidirectional LSTM<br/>(32 units each direction)"]
    D --> E["Dropout (0.3) +<br/>Dense (16, ReLU)"]
    E --> F["Sigmoid Output<br/>(0.0 – 1.0)"]
    F --> G["Positive / Negative<br/>+ Confidence Score"]
```

---

## ✨ Features

- **Real-time Sentiment Prediction:** Instant classification of user-entered movie reviews as Positive, Negative, or Neutral / Uncertain.
- **Confidence Breakdown & Visual Bars:** Displays prediction confidence percentage, raw positivity score, strength label (*Strong*, *Moderate*, *Borderline*), and dual probability bars.
- **Unknown Word / Movie-Title Guard:** Detects inputs with zero recognized vocabulary words (e.g., entering just a movie title like `"Interstellar"`) and prompts for an actual review instead of forcing a misleading Negative prediction.
- **Neutral / Uncertain Zone:** Adjustable margin around the decision threshold (default `±0.10`, i.e., `0.40 – 0.60`) for mixed or borderline reviews.
- **Model Insight (Token Coverage):** Collapsible breakdown showing how many words were recognized from the 10,000-word vocabulary, truncation warnings past 200 tokens, and out-of-vocabulary words (`[UNK]`).
- **Adjustable Decision Threshold:** Sidebar slider (default `0.50`) to experiment with the classification cutoff.
- **One-Click Sample Reviews:** Built-in Positive, Negative, and Mixed sample buttons to test the app quickly.
- **Session History & Summary Stats:** Tracks recent predictions (with timestamp, snippet, sentiment, confidence, and score) plus live Positive / Neutral / Negative counts in the sidebar.
- **Keras 3.16+ Compatibility:** Automatically handles `TextVectorization` reload issues on newer TensorFlow/Keras versions caused by Unicode line-break characters (e.g., `U+0085`) inside `vocabulary.txt`, preserving the exact 10,000-token index mapping.
- **Live Text Metadata:** Shows word and character counts while typing, with helpful hints for very short inputs.
- **Cached Resource Loading:** Uses `@st.cache_resource` so the Keras model and vectorizer load once per session.

---

## 📂 Dataset

- **Dataset:** IMDb Movie Reviews Dataset
- **Total Reviews:** 50,000
- **After Removing Duplicates:** 49,582 reviews
- **Classes:** Binary — `Positive` (`1`) and `Negative` (`0`)

---

## 🧠 Model Architecture

Inspected directly from `imdb_sentiment_model.keras` (saved with Keras `3.13.2`):

| Layer | Type | Configuration |
| :--- | :--- | :--- |
| 1 | `InputLayer` | Shape `(None, 200)`, dtype `int64` |
| 2 | `Embedding` | `input_dim=10000`, `output_dim=64`, `mask_zero=True` |
| 3 | `Bidirectional(LSTM)` | `units=32` (`merge_mode="concat"` → 64 features) |
| 4 | `Dropout` | `rate=0.3` |
| 5 | `Dense` | `units=16`, activation `relu` |
| 6 | `Dense` | `units=1`, activation `sigmoid` |

- **Optimizer:** Adam (`learning_rate=0.001`)
- **Loss Function:** Binary Crossentropy
- **Metric:** Accuracy
- **Reported Test Accuracy:** **86.59%**

---

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow / Keras (BiLSTM, Embedding, `TextVectorization`)
- **Frontend / Web App:** Streamlit
- **Utilities:** NumPy, Pickle, Pathlib

---

## 💻 Getting Started

### Prerequisites
- Python **3.10 – 3.12** is recommended for smooth TensorFlow compatibility.

### 1. Clone the Repository
```bash
git clone https://github.com/priyanshu4487/movie-review-sentiment-analysis.git
cd movie-review-sentiment-analysis
```

### 2. Create & Activate a Virtual Environment (Recommended)
```bash
python -m venv .venv
```

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app.py
```

### 5. Open in Browser
Visit the local URL printed in your terminal (usually):
```text
http://localhost:8501
```

---

## 📁 Project Structure

```text
movie-review-sentiment-analysis/
├── app.py                       # Streamlit web application & inference pipeline
├── imdb_sentiment_model.keras   # Trained BiLSTM sentiment model
├── imdb_vectorizer.pkl          # Saved TensorFlow TextVectorization layer
├── requirements.txt             # Runtime Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Git ignore rules
```

---

## 🔮 Future Improvements

- Add multi-class sentiment analysis (e.g., Positive, Neutral, Negative).
- Highlight influential words contributing to each prediction (explainability).
- Support batch CSV upload for analyzing multiple reviews at once.
- Benchmark transformer-based models (e.g., DistilBERT) against the BiLSTM baseline.
- Deploy live on Streamlit Community Cloud.

---

## 👨‍💻 Author

**Priyanshu**  
- GitHub: [@priyanshu4487](https://github.com/priyanshu4487)
- Project Repository: [movie-review-sentiment-analysis](https://github.com/priyanshu4487/movie-review-sentiment-analysis)

---

⭐ If you find this project useful, consider giving it a star on GitHub!
