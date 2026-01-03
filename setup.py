import os
from google import genai

os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY_HERE"

client = genai.Client()
print("Client ready!")
