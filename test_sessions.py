import asyncio
from sessions import SessionAwareAgent

async def main():
    agent = SessionAwareAgent()
    session_id = "test-001"

    messages = [
        "Hi, my name is Alice",
        "I am learning AI agents",
        "What is my name?",
        "What am I learning?"
    ]

    for msg in messages:
        print("User:", msg)
        reply = await agent.chat(session_id, msg)
        print("Agent:", reply)
        print("-" * 40)

asyncio.run(main())
