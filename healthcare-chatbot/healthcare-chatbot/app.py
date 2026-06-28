"""
Healthcare Chatbot — Streamlit Web Interface
Run with: streamlit run app.py
"""

import streamlit as st
from src.chatbot import HealthcareChatbot

st.set_page_config(page_title="Healthcare Chatbot", page_icon="🏥", layout="centered")

st.title("🏥 Healthcare Chatbot")
st.markdown("*Your AI-powered symptom checker and health assistant*")
st.caption("⚠️ For informational purposes only — not a substitute for professional medical advice.")
st.markdown("---")

# Initialize chatbot in session state
if "chatbot" not in st.session_state:
    st.session_state.chatbot = HealthcareChatbot()
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your healthcare assistant. Describe your symptoms or ask a health question!"}
    ]

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Describe your symptoms..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    result = st.session_state.chatbot.respond(prompt)

    with st.chat_message("assistant"):
        st.markdown(result["bot"])
        st.caption(f"Intent detected: `{result['intent']}` | {result['timestamp']}")

    st.session_state.messages.append({"role": "assistant", "content": result["bot"]})

# Sidebar
with st.sidebar:
    st.header("💊 Quick Topics")
    topics = ["Fever", "Headache", "Cold & Cough", "Diabetes", "Anxiety", "First Aid", "BMI"]
    for topic in topics:
        if st.button(topic):
            prompt = topic.lower()
            result = st.session_state.chatbot.respond(prompt)
            st.session_state.messages.append({"role": "user", "content": topic})
            st.session_state.messages.append({"role": "assistant", "content": result["bot"]})
            st.rerun()

    st.markdown("---")
    if st.button("🗑 Clear Chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat cleared! How can I help you?"}
        ]
        st.rerun()

    if st.button("💾 Save Conversation"):
        st.session_state.chatbot.save_history()
        st.success("Saved to conversation_log.json")
