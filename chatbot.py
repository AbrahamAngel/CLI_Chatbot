import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = {
    "role": "system",
    "content": "You are a helpful assistant. Keep responses concise and under 150 words unless the user asks for detail."
}

messages = [SYSTEM_PROMPT]

# Available models on Groq
MODELS = {
    "1": ("openai/gpt-oss-20b", "GPT-OSS 20B (fast, lightweight)"),
    "2": ("openai/gpt-oss-120b", "GPT-OSS 120B (slower, smarter)"),
}

# Let user pick a model
print("\nChoose a model:")
for key, (model_id, desc) in MODELS.items():
    print(f"  {key}. {desc}")

choice = input("\nEnter choice (default 1): ").strip() or "1"
selected_model = MODELS.get(choice, MODELS["1"])[0]
print(f"\nUsing: {selected_model}")
print("=" * 40)
print("Commands:  /exit  /clear  /model  /temp <value>")
print("=" * 40)

temperature = 0.7

while True:
    user_input = input("\nYou: ").strip()

    if not user_input:
        continue

    # Commands
    if user_input == "/exit":
        print("Goodbye!")
        break

    if user_input == "/clear":
        messages = [SYSTEM_PROMPT]
        print("Conversation cleared.")
        continue

    if user_input == "/model":
        print("\nChoose a model:")
        for key, (model_id, desc) in MODELS.items():
            print(f"  {key}. {desc}")
        choice = input("Enter choice: ").strip()
        if choice in MODELS:
            selected_model = MODELS[choice][0]
            print(f"Switched to: {selected_model}")
        continue

    if user_input.startswith("/temp"):
        try:
            temperature = float(user_input.split()[1])
            print(f"Temperature set to: {temperature}")
        except (IndexError, ValueError):
            print("Usage: /temp 0.7")
        continue

    messages.append({"role": "user", "content": user_input})

    print("\nAI: ", end="", flush=True)

    try:
        stream = client.chat.completions.create(
            model=selected_model,
            messages=messages,
            temperature=temperature,
            max_tokens=1024,
            stream=True
        )

        ai_reply = ""
        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                print(token, end="", flush=True)
                ai_reply += token

        print()
        messages.append({"role": "assistant", "content": ai_reply})

        # Show token count (approximate)
        total_chars = sum(len(m["content"]) for m in messages)
        print(f"  [~{total_chars // 4} tokens in history]")

    except Exception as e:
        print(f"\nError: {e}")
        messages.pop()  # Remove the failed user message