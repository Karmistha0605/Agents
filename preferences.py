from dataclasses import dataclass, field
from typing import List
from google import genai

@dataclass
class UserPreferences:
    name: str = None
    language: str = "English"
    expertise_level: str = "intermediate"
    topics_of_interest: List[str] = field(default_factory=list)

    def to_prompt_context(self):
        parts = []
        if self.name:
            parts.append(f"User name: {self.name}")
        if self.topics_of_interest:
            parts.append(f"Interested in {', '.join(self.topics_of_interest)}")
        parts.append(f"Expertise level: {self.expertise_level}")
        return ". ".join(parts)

class PersonalizedAgent:
    def __init__(self):
        self.client = genai.Client()
        self.preferences = {}

    def get_prefs(self, user_id):
        if user_id not in self.preferences:
            self.preferences[user_id] = UserPreferences()
        return self.preferences[user_id]

    async def chat(self, user_id, message):
        prefs = self.get_prefs(user_id)
        self.extract_prefs(prefs, message)

        prompt = f"""
You are a helpful assistant.

User context:
{prefs.to_prompt_context()}

User: {message}
"""

        result = self.client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return result.text

    def extract_prefs(self, prefs, message):
        msg = message.lower()

        if "my name is" in msg:
            prefs.name = message.split("name is")[-1].strip().split()[0]

        if "beginner" in msg:
            prefs.expertise_level = "beginner"
        if "advanced" in msg:
            prefs.expertise_level = "advanced"

        for topic in ["ai", "python", "machine learning", "agents"]:
            if topic in msg and topic not in prefs.topics_of_interest:
                prefs.topics_of_interest.append(topic)

async def main():
    agent = PersonalizedAgent()
    await agent.chat("u1", "Hi my name is Bob, I'm a beginner interested in AI")
    response = await agent.chat("u1", "Explain neural networks")
    print(response)
