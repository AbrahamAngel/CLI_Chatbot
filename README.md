# Chat with PDF — RAG Pipeline

An AI-powered CLI tool that lets you ask questions about any PDF document using Retrieval Augmented Generation (RAG).

## Architecture

```
PDF → Load → Chunk → Embed → Store in pgvector
                                      ↓
User Question → Embed → Vector Search → Top Chunks + Question → LLM → Answer
```

## Tech Stack

- **Python 3.11** — core application
- **PostgreSQL + pgvector** — vector database for similarity search
- **Sentence Transformers** (all-MiniLM-L6-v2) — text embeddings (384 dimensions)
- **Groq API** — LLM inference (GPT-OSS-120B)
- **LangChain** — PDF loading and text chunking
- **Docker & Docker Compose** — containerized database with healthchecks
- **GitHub Actions** — CI pipeline (lint, DB tests, embedding tests)

## Setup

### Prerequisites
- Python 3.11+
- Docker Desktop
- Groq API key ([console.groq.com](https://console.groq.com))

### 1. Clone and install
```bash
git clone https://github.com/AbrahamAngel/CLI_Chatbot.git
cd CLI_Chatbot
python -m venv cli_env
source cli_env/Scripts/activate  # Windows
pip install -r requirements.txt
```

### 2. Configure environment
Create a `.env` file:
```
GROQ_API_KEY=your_key_here
DB_HOST=localhost
DB_PORT=5433
DB_NAME=chatpdf
DB_USER=your_user
DB_PASSWORD=your_password
```

### 3. Start the database
```bash
docker compose up -d
```

### 4. Run
```bash
python chat_pdf.py "path/to/your/file.pdf"
```

## CI/CD

GitHub Actions runs on every push:
- Code linting (flake8)
- pgvector connection test
- PDF loader verification
- Embedding model validation

## Project Structure

```
├── chat_pdf.py          # RAG pipeline (load, chunk, embed, search, answer)
├── chatbot.py           # CLI chatbot with streaming and model switching
├── report_generator.py  # Multi-step LLM report generator
├── Dockerfile           # App containerization
├── docker-compose.yml   # Multi-service setup (DB + app)
├── requirements.txt     # Python dependencies
├── .env                 # Credentials (not committed)
└── .github/workflows/
    └── ci.yml           # CI pipeline
```
