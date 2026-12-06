import os
import sys
import psycopg2

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pgvector.psycopg2 import register_vector
from groq import Groq

load_dotenv()

# --- Step 1: Load PDF ---
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages")
    return pages

# --- Step 2: Chunk ---
def chunk_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks")
    return chunks

# --- Step 3: Create embeddings ---
def get_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [chunk.page_content for chunk in chunks]
    embeddings = model.encode(texts)
    print(f"Created {len(embeddings)} embeddings (dimension: {embeddings[0].shape[0]})")
    return texts, embeddings

# --- Step 4: Store in pgvector ---
def store_in_db(texts, embeddings):
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )
    register_vector(conn)
    cur = conn.cursor()

    # Create table
    cur.execute("DROP TABLE IF EXISTS pdf_chunks")
    cur.execute("""
        CREATE TABLE pdf_chunks (
            id SERIAL PRIMARY KEY,
            content TEXT,
            embedding vector(384)
        )
    """)

    # Insert chunks
    for text, emb in zip(texts, embeddings):
        cur.execute(
            "INSERT INTO pdf_chunks (content, embedding) VALUES (%s, %s)",
            (text, emb.tolist())
        )

    conn.commit()
    cur.close()
    conn.close()
    print(f"Stored {len(texts)} chunks in pgvector")

# --- Step 5: Search similar chunks ---
def search(query, top_k=3):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode([query])[0]

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD")
    )
    register_vector(conn)
    cur = conn.cursor()

    cur.execute(
        "SELECT content, embedding <-> %s::vector AS distance FROM pdf_chunks ORDER BY distance LIMIT %s",
        (query_embedding.tolist(), top_k)
    )

    results = cur.fetchall()
    cur.close()
    conn.close()
    return results

# --- Step 6: Ask LLM with context ---
def ask_llm(query, context_chunks):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    context = "\n\n".join([chunk[0] for chunk in context_chunks])

    messages = [
        {
            "role": "system",
            "content": "You answer questions based ONLY on the provided context. Extract the answer directly from the text. Be specific and quote from the context when possible. If the context truly doesn't contain the answer, say 'I don't have that information in the document.'"        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}"
        }
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        temperature=0.3,
        max_tokens=512
    )

    return response.choices[0].message.content
# --- Main ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python chat_pdf.py <pdf-path>")
        sys.exit(1)

    # Load, chunk, embed, store
    pages = load_pdf(sys.argv[1])
    chunks = chunk_documents(pages)
    texts, embeddings = get_embeddings(chunks)
    store_in_db(texts, embeddings)

    # Test search
    print("\n" + "=" * 40)
    print("PDF loaded! Ask questions (type 'exit' to quit)")
    print("=" * 40)

    while True:
        query = input("\nQuestion: ").strip()
        if query.lower() == "exit":
            break

        results = search(query, top_k=5)
        answer = ask_llm(query, results)
        print(f"\nAnswer: {answer}")