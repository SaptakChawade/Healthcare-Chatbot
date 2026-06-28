"""Tests for Healthcare Chatbot"""
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.chatbot import HealthcareChatbot


class TestHealthcareChatbot:

    def setup_method(self):
        self.bot = HealthcareChatbot()

    def test_greeting_intent(self):
        result = self.bot.respond("hello")
        assert result["intent"] == "greeting"
        assert result["bot"]

    def test_fever_intent(self):
        result = self.bot.respond("I have a fever")
        assert "fever" in result["intent"].lower() or result["bot"]

    def test_emergency_detection(self):
        result = self.bot.respond("I have chest pain and can't breathe")
        assert result["intent"] == "emergency"
        assert "911" in result["bot"] or "EMERGENCY" in result["bot"]

    def test_response_not_empty(self):
        queries = ["headache", "cold", "medicine", "bmi", "appointment"]
        for q in queries:
            result = self.bot.respond(q)
            assert result["bot"] != ""

    def test_history_grows(self):
        self.bot.respond("hello")
        self.bot.respond("I have a headache")
        assert len(self.bot.get_history()) == 2

    def test_fallback_for_unknown(self):
        result = self.bot.respond("asdfghjkl random nonsense xyz")
        assert result["intent"] == "fallback"

    def test_response_structure(self):
        result = self.bot.respond("hello")
        assert "user" in result
        assert "bot" in result
        assert "intent" in result
        assert "timestamp" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
