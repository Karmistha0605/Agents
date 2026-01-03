from dataclasses import dataclass, field
from typing import List, Dict, Any
from datetime import datetime
from google import genai


@dataclass
class ConversationSession:
    session_id: str
    user_id: str = "default"
    history: List[Dict[str, str]] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    def add_turn(self, role: str, content: str):
        self.history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

    def get_history_text(self, max_turns: int = 10) -> str:
        recent = self.history[-max_turns:]
        return "\n".join(
            f"{t['role'].capitalize()}: {t['content']}"
            for t in recent
        )

class SessionAwareAgent:
    def __init__(self, model="gemini-2.0-flash"):
        self.client = genai.Client()
        self.model = model
        self.sessions = {}

    def get_or_create_session(self, session_id: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationSession(session_id)
        return self.sessions[session_id]

    async def chat(self, session_id: str, message: str):
        session = self.get_or_create_session(session_id)

        history = session.get_history_text()

        prompt = f"""
You are a helpful assistant.

Conversation so far:
{history}

User: {message}
"""

        result = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        response = result.text

        session.add_turn("user", message)
        session.add_turn("assistant", response)

        return response
