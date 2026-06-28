<div align="center">

# 🏥 Healthcare Chatbot

**NLP-powered symptom checker and health Q&A assistant with emergency detection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF-orange)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Chat%20UI-red?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

*Type your symptoms → Get instant health information, triage guidance & emergency alerts*

</div>

---

## 🎯 What It Does

An NLP-based healthcare chatbot that:
- Identifies **health intent** from natural language using TF-IDF + cosine similarity
- Provides **evidence-based** health information for 10+ symptom categories
- Detects **medical emergencies** (chest pain, unconsciousness, stroke) and triggers alerts
- Features a clean **Streamlit chat interface** with quick-topic buttons
- **Logs conversations** to JSON for review

---

## 💬 Supported Topics

| Category | Example Queries |
|---|---|
| 🌡️ Fever | "I have a high temperature", "feeling hot with chills" |
| 🤕 Headache / Migraine | "I have a bad headache", "migraine for 2 days" |
| 🤧 Cold & Cough | "runny nose and sore throat", "I keep sneezing" |
| ❤️ Heart / Chest | "chest tightness", "heart pain" *(→ emergency alert)* |
| 🩸 Diabetes | "high blood sugar", "frequent urination and thirst" |
| 🧠 Anxiety & Stress | "panic attack", "I feel very anxious" |
| 🩹 First Aid | "I have a deep cut", "how to treat a burn" |
| 💊 Medication | "what medicine for fever", "drug dosage" |
| 📅 Appointments | "how to see a doctor", "book appointment" |
| 📏 BMI | "am I overweight", "body mass index" |

---

## 📸 Screenshots

> *(Add your Streamlit chat screenshots here)*

---

## 🏗️ Project Structure

```
healthcare-chatbot/
├── app.py                    # Streamlit chat interface
├── requirements.txt
│
├── src/
│   └── chatbot.py            # HealthcareChatbot class + knowledge base
│
├── tests/
│   └── test_chatbot.py       # Unit tests
│
└── conversation_log.json     # Auto-saved chat logs (generated on exit)
```

---

## 🚀 Installation & Run

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/healthcare-chatbot.git
cd healthcare-chatbot

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Streamlit Web App

```bash
streamlit run app.py
```

### 3. Run CLI Version

```bash
python src/chatbot.py
```

```
============================================================
🏥  Healthcare Chatbot — Symptom Checker & Health Assistant
============================================================
Type your symptoms or health questions. Type 'quit' to exit.

You: I have a fever and headache
Bot [symptom_fever]: Fever (above 100.4°F / 38°C) can indicate infection...
                      Stay hydrated, rest, and monitor temperature...

You: chest pain
Bot [emergency]: 🚨 EMERGENCY DETECTED: Please call 911 immediately...
```

### 4. Run Tests

```bash
pytest tests/ -v
```

---

## 🧠 How It Works

```
User Input
    │
    ▼
Text Preprocessing (lowercase, remove punctuation)
    │
    ▼
Emergency Keyword Check ──► 🚨 Emergency Response
    │
    ▼
TF-IDF Vectorization
    │
    ▼
Cosine Similarity vs. Intent Corpus (threshold: 0.15)
    │
    ▼
Intent Classification → Response Selection
    │
    ▼
Structured Response + Conversation Log
```

**NLP Pipeline:**
- `TfidfVectorizer` with bigrams (`ngram_range=(1,2)`)
- `cosine_similarity` for intent matching (no training needed — zero-shot)
- Rule-based emergency detection layer on top

---

## ⚠️ Disclaimer

This chatbot is for **educational and informational purposes only**. It does **not** provide medical diagnosis or treatment. Always consult a licensed healthcare professional for medical decisions.

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

