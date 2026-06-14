import streamlit as st
import pickle
import numpy as np

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentimentIQ – Emotion Detector",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

/* ── Root & background ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0f0c29, #1a1040, #0f0c29);
    min-height: 100vh;
}

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
}
.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #f472b6, #fb923c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
    line-height: 1.1;
}
.hero p {
    color: #a0aec0;
    font-size: 1rem;
    margin: 0;
}

/* ── Input card ── */
.input-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(167,139,250,0.2);
    border-radius: 16px;
    padding: 1.8rem;
    margin: 1.5rem 0;
    backdrop-filter: blur(10px);
}

/* ── Textarea override ── */
.stTextArea textarea {
    background: rgba(15, 12, 41, 0.8) !important;
    border: 1.5px solid rgba(167,139,250,0.35) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1rem !important;
    padding: 1rem !important;
    transition: border 0.2s;
}
.stTextArea textarea:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.15) !important;
}

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #a855f7) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2.5rem !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.5px;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #6d28d9, #9333ea) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}

/* ── Result card ── */
.result-card {
    border-radius: 16px;
    padding: 1.8rem;
    margin-top: 1.5rem;
    text-align: center;
}
.emotion-badge {
    display: inline-block;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    padding: 0.6rem 2rem;
    border-radius: 50px;
    margin-bottom: 0.5rem;
}
.confidence-label {
    color: #a0aec0;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}
.confidence-value {
    font-size: 1.4rem;
    font-weight: 600;
    color: #e2e8f0;
}

/* ── Prob bars ── */
.prob-container {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1.4rem;
    margin-top: 1.2rem;
}
.prob-row {
    display: flex;
    align-items: center;
    margin-bottom: 0.75rem;
    gap: 0.8rem;
}
.prob-label {
    min-width: 90px;
    color: #cbd5e0;
    font-size: 0.85rem;
    font-weight: 500;
    display: flex;
    align-items: center;
    gap: 6px;
}
.prob-bar-bg {
    flex: 1;
    background: rgba(255,255,255,0.07);
    border-radius: 50px;
    height: 8px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 50px;
    transition: width 0.6s ease;
}
.prob-pct {
    min-width: 42px;
    text-align: right;
    color: #e2e8f0;
    font-size: 0.82rem;
    font-weight: 600;
}

/* ── Example chips ── */
.chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.8rem;
}
.chip {
    background: rgba(167,139,250,0.12);
    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 50px;
    padding: 0.3rem 0.9rem;
    color: #c4b5fd;
    font-size: 0.8rem;
    cursor: pointer;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #4a5568;
    font-size: 0.78rem;
    padding: 2rem 0 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Emotion config ─────────────────────────────────────────────────────────────
EMOTION_CONFIG = {
    "joy":      {"emoji": "😄", "color": "#fbbf24", "gradient": "linear-gradient(135deg,#f59e0b,#fbbf24)", "bg": "rgba(251,191,36,0.1)",  "bar": "#fbbf24"},
    "love":     {"emoji": "❤️", "color": "#f87171", "gradient": "linear-gradient(135deg,#ef4444,#f87171)", "bg": "rgba(248,113,113,0.1)", "bar": "#f87171"},
    "sadness":  {"emoji": "😢", "color": "#60a5fa", "gradient": "linear-gradient(135deg,#3b82f6,#60a5fa)", "bg": "rgba(96,165,250,0.1)",  "bar": "#60a5fa"},
    "anger":    {"emoji": "😡", "color": "#f97316", "gradient": "linear-gradient(135deg,#ea580c,#f97316)", "bg": "rgba(249,115,22,0.1)",  "bar": "#f97316"},
    "fear":     {"emoji": "😨", "color": "#a78bfa", "gradient": "linear-gradient(135deg,#7c3aed,#a78bfa)", "bg": "rgba(167,139,250,0.1)", "bar": "#a78bfa"},
    "surprise": {"emoji": "😲", "color": "#34d399", "gradient": "linear-gradient(135deg,#10b981,#34d399)", "bg": "rgba(52,211,153,0.1)",  "bar": "#34d399"},
}

EXAMPLES = [
    "I finally got the job offer I've been waiting for!",
    "I miss my grandmother so much every single day.",
    "How dare they treat people like that, it's outrageous!",
    "What on earth just happened? I'm completely speechless.",
    "I'm terrified of what might happen next.",
    "You make every moment feel magical 💕",
]

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("tf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("logis_model_sentiment.pkl", "rb") as f:
        model = pickle.load(f)
    with open("columns.pkl", "rb") as f:
        columns = pickle.load(f)
    return vectorizer, model, columns

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🧠 SentimentIQ</h1>
    <p>Detect the emotion behind any text — powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ── Load models with error handling ───────────────────────────────────────────
try:
    vectorizer, model, columns = load_models()
    model_loaded = True
except FileNotFoundError as e:
    model_loaded = False
    st.error(f"⚠️ Model file not found: `{e}`. Make sure all 3 `.pkl` files are in the same folder as `app.py`.")

# ── Input section ─────────────────────────────────────────────────────────────
st.markdown('<div class="input-card">', unsafe_allow_html=True)
st.markdown("**✍️ Enter your text below**")

# Session state for text
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

user_input = st.text_area(
    label="",
    value=st.session_state.input_text,
    placeholder="Type something like: 'I can't believe how amazing this day has been!'",
    height=130,
    key="text_input",
    label_visibility="collapsed",
)

st.markdown("**💡 Try an example:**")
cols = st.columns(3)
for i, example in enumerate(EXAMPLES):
    if cols[i % 3].button(f"{'😊 Joy' if 'job' in example or 'magical' in example else '😢 Sad' if 'miss' in example else '😡 Anger' if 'dare' in example else '😲 Surprise' if 'speechless' in example else '😨 Fear' if 'terrified' in example else '❤️ Love'}", key=f"ex_{i}", help=example):
        st.session_state.input_text = example
        st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

# ── Analyse button ────────────────────────────────────────────────────────────
analyze = st.button("🔍  Analyse Emotion", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if analyze:
    text = user_input.strip()
    if not text:
        st.warning("Please enter some text before analysing.")
    elif not model_loaded:
        st.error("Cannot analyse — model files are missing.")
    else:
        with st.spinner("Reading the emotion…"):
            vec_input = vectorizer.transform([text])
            prediction = model.predict(vec_input)[0]
            probabilities = model.predict_proba(vec_input)[0]
            class_labels = model.classes_

        cfg = EMOTION_CONFIG.get(prediction, {"emoji": "🤔", "color": "#e2e8f0", "gradient": "linear-gradient(135deg,#4a5568,#718096)", "bg": "rgba(255,255,255,0.05)", "bar": "#e2e8f0"})
        confidence = probabilities.max() * 100

        # ── Top result ──
        st.markdown(f"""
        <div class="result-card" style="background:{cfg['bg']}; border:1px solid {cfg['color']}33;">
            <div class="emotion-badge" style="background:{cfg['gradient']}; color:white;">
                {cfg['emoji']} {prediction.upper()}
            </div>
            <div class="confidence-label">Confidence Score</div>
            <div class="confidence-value">{confidence:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # ── All probabilities ──
        st.markdown('<div class="prob-container">', unsafe_allow_html=True)
        st.markdown("**📊 Emotion Breakdown**")

        sorted_indices = np.argsort(probabilities)[::-1]
        for idx in sorted_indices:
            label = class_labels[idx]
            prob  = probabilities[idx] * 100
            ecfg  = EMOTION_CONFIG.get(label, {"emoji": "🔹", "bar": "#a0aec0"})
            st.markdown(f"""
            <div class="prob-row">
                <div class="prob-label">{ecfg['emoji']} {label.capitalize()}</div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill" style="width:{prob:.1f}%; background:{ecfg['bar']};"></div>
                </div>
                <div class="prob-pct">{prob:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # ── Fun insight ──
        INSIGHTS = {
            "joy":      "☀️ Bright and positive vibes! This text radiates happiness.",
            "love":     "💕 Warmth detected. There's real affection in these words.",
            "sadness":  "🌧️ A touch of sorrow. It's okay to feel — emotions are human.",
            "anger":    "🔥 High intensity! Strong frustration comes through clearly.",
            "fear":     "🌀 Anxiety or worry is the dominant tone here.",
            "surprise": "⚡ Unexpected twist! Shock and amazement come through.",
        }
        st.info(INSIGHTS.get(prediction, "🤖 Interesting text — the model has spoken!"))

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit · Logistic Regression · TF-IDF<br>
    Part of the <strong>Learning ML from Scratch</strong> series
</div>
""", unsafe_allow_html=True)
