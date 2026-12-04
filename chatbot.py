import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# System prompt — controls HOW the AI behaves
SYSTEM_PROMPT = {
    "role": "system",
    "content": "You are a helpful assistant. Keep responses concise and under 150 words unless the user asks for detail."
}

# Conversation history starts with the system prompt
messages = [SYSTEM_PROMPT]

print("CLI Chatbot (type 'exit' to quit)")
print("-" * 40)

while True:
    user_input = input("\nYou: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Goodbye!")
        break

    messages.append({"role": "user", "content": user_input})

    # Streaming — tokens appear one by one like ChatGPT
    print("\nAI: ", end="", flush=True)

    stream = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        temperature=0.7,
        max_tokens=1024,
        stream=True  # THIS enables streaming
    )

    # Collect the full response while printing token by token
    ai_reply = ""
    for chunk in stream:
        token = chunk.choices[0].delta.content
        if token:
            print(token, end="", flush=True)
            ai_reply += token

    print()  # New line after response

    messages.append({"role": "assistant", "content": ai_reply})