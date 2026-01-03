import numpy as np
from typing import List, Tuple
import genai

class SimpleVectorMemory:
    """In-memory vector storage with cosine similarity search"""
    
    def __init__(self):
        self.client = genai.Client()
        self.memories: List[Tuple[np.ndarray, str, dict]] = []
    
    def _embed(self, text: str) -> np.ndarray:
        """Get embedding for text"""
        result = self.client.models.embed_content(
            model="text-embedding-004",
            content=text
        )
        return np.array(result.embedding)
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def store(self, text: str, metadata: dict = None):
        """Store a memory"""
        embedding = self._embed(text)
        self.memories.append((embedding, text, metadata or {}))
        print(f"Stored: {text[:50]}...")
    
    def search(self, query: str, top_k: int = 3) -> List[dict]:
        """Search for similar memories"""
        if not self.memories:
            return []
        
        query_embedding = self._embed(query)
        
        results = []
        for emb, text, meta in self.memories:
            score = self._cosine_similarity(query_embedding, emb)
            results.append({
                "text": text,
                "metadata": meta,
                "score": float(score)
            })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]


memory = SimpleVectorMemory()

memory.store("The user's favorite programming language is Python", {"type": "preference"})
memory.store("The user works at a tech startup in San Francisco", {"type": "fact"})
memory.store("The user is building an AI chatbot for customer service", {"type": "project"})
memory.store("The user prefers detailed explanations with code examples", {"type": "preference"})

results = memory.search("What programming language does the user prefer?")
for r in results:
    print(f"Score: {r['score']:.3f} - {r['text']}")


class MemoryAgent:
    """Agent with long-term memory"""
    
    def __init__(self):
        self.client = genai.Client()
        self.memory = SimpleVectorMemory()
        self.conversation_history: List[str] = []
    
    async def remember(self, fact: str, metadata: dict = None):
        """Explicitly store a fact in memory"""
        self.memory.store(fact, metadata)
    
    async def chat(self, message: str) -> str:
        """Chat with memory-augmented context"""
        
        relevant = self.memory.search(message, top_k=3)
        
        memory_context = ""
        if relevant:
            memory_context = "\n\nRelevant memories:\n"
            for m in relevant:
                if m["score"] > 0.5:
                    memory_context += f"- {m['text']} (relevance: {m['score']:.2f})\n"
        
        recent_history = "\n".join(self.conversation_history[-6:])
        
        prompt = f"""You are a helpful assistant with access to memories about the user.

Recent conversation:
{recent_history}
{memory_context}

User: {message}

Use relevant memories to personalize your response.
If you learn something new about the user, acknowledge it."""

        result = self.client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        response = result.text
        
        self.conversation_history.append(f"User: {message}")
        self.conversation_history.append(f"Assistant: {response}")
        
        await self._extract_facts(message)
        
        return response
    
    async def _extract_facts(self, message: str):
        """Extract facts from user message"""
        extraction_prompt = f"""Extract any factual information about the user from this message.
Return as a JSON list of facts, or empty list if none.

Message: {message}

Example output: ["User's name is Alice", "User works in healthcare"]
Return only the JSON list, nothing else."""

        result = self.client.models.generate_content(
            model="gemini-2.0-flash",
            contents=extraction_prompt
        )
        
        try:
            import json
            facts = json.loads(result.text.strip())
            for fact in facts:
                if fact and len(fact) > 10:
                    self.memory.store(fact, {"type": "extracted", "source": "conversation"})
        except:
            pass


memory_agent = MemoryAgent()

await memory_agent.remember("User prefers concise answers")
await memory_agent.remember("User is working on a machine learning project")

print("=" * 50)
response = await memory_agent.chat("I'm having trouble with my ML model's accuracy")
print(f"Agent: {response}\n")

response = await memory_agent.chat("I'm using Python with scikit-learn")
print(f"Agent: {response}\n")

response = await memory_agent.chat("What do you know about my preferences?")
print(f"Agent: {response}")
