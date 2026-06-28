"""
Healthcare Chatbot — NLP-based symptom checker and medical Q&A assistant
Uses TF-IDF + cosine similarity for intent matching + rule-based response engine
"""

import re
import json
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


# ─── Medical Knowledge Base ──────────────────────────────────────────────────

INTENTS = {
    "greeting": {
        "patterns": ["hello", "hi", "hey", "good morning", "good evening", "greetings"],
        "responses": [
            "Hello! I'm your healthcare assistant. How can I help you today?",
            "Hi there! I'm here to help with health information. What are your symptoms?",
        ],
    },
    "symptom_fever": {
        "patterns": ["fever", "high temperature", "body temperature", "feeling hot", "chills with fever"],
        "responses": [
            "Fever (above 100.4°F / 38°C) can indicate infection or inflammation. "
            "Stay hydrated, rest well, and monitor temperature. Seek medical care if fever "
            "exceeds 103°F, lasts more than 3 days, or is accompanied by severe headache or rash.",
        ],
    },
    "symptom_headache": {
        "patterns": ["headache", "head pain", "migraine", "head hurts", "throbbing head"],
        "responses": [
            "Headaches can be caused by tension, dehydration, poor sleep, or migraines. "
            "Try resting in a quiet room, staying hydrated, and OTC pain relief. "
            "Seek immediate care for sudden severe headache, headache with stiff neck or vision changes.",
        ],
    },
    "symptom_cold_cough": {
        "patterns": ["cold", "cough", "runny nose", "sore throat", "sneezing", "congestion"],
        "responses": [
            "Cold symptoms typically include runny nose, sore throat, and mild cough. "
            "Rest, stay hydrated, use saline nasal rinse, and OTC remedies for relief. "
            "See a doctor if symptoms worsen after 10 days, or if you develop high fever.",
        ],
    },
    "symptom_chest_pain": {
        "patterns": ["chest pain", "chest tightness", "chest pressure", "heart pain", "chest discomfort"],
        "responses": [
            "⚠️ URGENT: Chest pain can be a sign of a heart attack or other serious condition. "
            "Call emergency services (911) immediately if you experience: crushing chest pain, "
            "pain spreading to arm/jaw/back, shortness of breath, or sweating.",
        ],
    },
    "symptom_diabetes": {
        "patterns": ["diabetes", "high blood sugar", "blood glucose", "frequent urination thirst", "insulin"],
        "responses": [
            "Common diabetes symptoms include excessive thirst, frequent urination, fatigue, "
            "blurred vision, and slow wound healing. Consult your doctor for blood glucose testing. "
            "Managing diet, exercise, and medication are key to diabetes control.",
        ],
    },
    "symptom_anxiety": {
        "patterns": ["anxiety", "anxious", "panic attack", "stress", "nervous", "worry"],
        "responses": [
            "Anxiety symptoms include racing heart, sweating, trembling, and excessive worry. "
            "Try deep breathing (4-7-8 technique), mindfulness, and regular exercise. "
            "Consider speaking with a mental health professional if anxiety impacts daily life.",
        ],
    },
    "first_aid": {
        "patterns": ["first aid", "emergency", "cut", "bleeding", "burn", "fracture", "sprain"],
        "responses": [
            "For cuts/bleeding: Apply direct pressure with clean cloth. For burns: Cool under "
            "running water for 10+ minutes — do NOT apply butter or ice. For fractures: "
            "Immobilize and seek emergency care. Always call 911 for life-threatening emergencies.",
        ],
    },
    "appointment": {
        "patterns": ["appointment", "doctor", "see a doctor", "visit hospital", "consult"],
        "responses": [
            "To schedule an appointment: contact your primary care physician or use your local "
            "hospital's online portal. For urgent care, visit a walk-in clinic. "
            "For emergencies, always go to the nearest ER or call 911.",
        ],
    },
    "medication": {
        "patterns": ["medicine", "medication", "drug", "tablet", "pill", "dose", "prescription"],
        "responses": [
            "I can provide general medication information, but dosing and prescriptions should "
            "always come from a licensed healthcare provider. Never self-medicate for serious conditions. "
            "Always read labels and complete full antibiotic courses as prescribed.",
        ],
    },
    "bmi": {
        "patterns": ["bmi", "body mass index", "am i overweight", "healthy weight", "obesity"],
        "responses": [
            "BMI = weight(kg) / height(m)². Categories: "
            "Underweight < 18.5 | Normal: 18.5–24.9 | Overweight: 25–29.9 | Obese ≥ 30. "
            "BMI is a screening tool, not a diagnostic measure. Consult a doctor for full assessment.",
        ],
    },
    "farewell": {
        "patterns": ["bye", "goodbye", "see you", "thanks", "thank you", "exit", "quit"],
        "responses": [
            "Take care and stay healthy! Remember: I'm here for information, always consult a doctor for medical decisions. Goodbye! 👋",
        ],
    },
    "fallback": {
        "patterns": [],
        "responses": [
            "I'm not sure I understood that. Could you describe your symptoms in more detail?",
            "I can help with general health queries. Please consult a doctor for specific medical advice.",
        ],
    },
}


# ─── Chatbot Engine ──────────────────────────────────────────────────────────

class HealthcareChatbot:
    def __init__(self):
        self.conversation_history = []
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.intent_labels = []
        self.intent_texts = []
        self._build_corpus()
        self._fit_vectorizer()

    def _build_corpus(self):
        for intent, data in INTENTS.items():
            if intent == "fallback":
                continue
            for pattern in data["patterns"]:
                self.intent_texts.append(pattern)
                self.intent_labels.append(intent)

    def _fit_vectorizer(self):
        if self.intent_texts:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.intent_texts)

    def _detect_intent(self, user_input: str) -> str:
        """Detect intent using TF-IDF cosine similarity."""
        cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", user_input.lower().strip())
        if not cleaned:
            return "fallback"

        input_vec = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(input_vec, self.tfidf_matrix).flatten()
        best_idx = np.argmax(similarities)

        if similarities[best_idx] > 0.15:
            return self.intent_labels[best_idx]
        return "fallback"

    def _get_response(self, intent: str) -> str:
        responses = INTENTS.get(intent, INTENTS["fallback"])["responses"]
        return np.random.choice(responses)

    def _check_emergency(self, text: str) -> bool:
        emergency_keywords = [
            "chest pain", "can't breathe", "unconscious", "heart attack",
            "stroke", "severe bleeding", "overdose", "suicide"
        ]
        return any(kw in text.lower() for kw in emergency_keywords)

    def respond(self, user_input: str) -> dict:
        """Process user input and return structured response."""
        timestamp = datetime.now().strftime("%H:%M:%S")

        # Emergency check
        if self._check_emergency(user_input):
            response = (
                "🚨 EMERGENCY DETECTED: Please call 911 (or your local emergency number) immediately. "
                "Do not delay — emergency medical services can save lives."
            )
            intent = "emergency"
        else:
            intent = self._detect_intent(user_input)
            response = self._get_response(intent)

        entry = {
            "timestamp": timestamp,
            "user": user_input,
            "bot": response,
            "intent": intent,
        }
        self.conversation_history.append(entry)

        return entry

    def get_history(self) -> list:
        return self.conversation_history

    def save_history(self, filepath: str = "conversation_log.json"):
        with open(filepath, "w") as f:
            json.dump(self.conversation_history, f, indent=2)
        print(f"✅ Conversation saved to {filepath}")


# ─── CLI Chat Loop ────────────────────────────────────────────────────────────

def run_cli():
    bot = HealthcareChatbot()
    print("\n" + "="*60)
    print("🏥  Healthcare Chatbot — Symptom Checker & Health Assistant")
    print("="*60)
    print("Type your symptoms or health questions. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye! Stay healthy.")
            break

        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit", "bye"]:
            print("Bot: Take care and stay healthy! Goodbye 👋")
            bot.save_history()
            break

        result = bot.respond(user_input)
        print(f"\nBot [{result['intent']}]: {result['bot']}\n")


if __name__ == "__main__":
    run_cli()
