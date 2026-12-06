import os
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from chat_pdf import load_pdf, chunk_documents, get_embeddings, store_in_db, search, ask_llm

load_dotenv()
app = Flask(__name__)


@app.route("/health")
def health():
    return jsonify({"status": "healthy", "service": "chat-pdf-rag"}), 200


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    query = data.get("query", "")
    if not query:
        return jsonify({"error": "No query provided"}), 400
    results = search(query, top_k=5)
    answer = ask_llm(query, results)
    return jsonify({"query": query, "answer": answer})


@app.route("/upload", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    path = f"/tmp/{file.filename}"
    file.save(path)
    pages = load_pdf(path)
    chunks = chunk_documents(pages)
    texts, embeddings = get_embeddings(chunks)
    store_in_db(texts, embeddings)
    return jsonify({"message": f"Loaded {len(chunks)} chunks from {file.filename}"})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)