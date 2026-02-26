# Agent GenAI Platform

A production-grade Retrieval-Augmented Generation (RAG) system for intelligent PDF document querying.

This platform allows users to upload PDF documents, index them using vector embeddings, and ask natural language questions powered by a Large Language Model (LLM). The system is deployed using Docker multi-container architecture.

--------------------------------------------------

OVERVIEW

Agent GenAI Platform implements a complete RAG pipeline:

1. PDF Upload
2. Text Chunking
3. Vector Embedding using SentenceTransformers
4. FAISS Vector Search
5. Groq LLM Answer Generation
6. Redis Caching
7. Streamlit Frontend
8. Docker Deployment

--------------------------------------------------

TECH STACK

- FastAPI
- FAISS
- SentenceTransformers
- Groq LLM API
- Redis
- Streamlit
- Docker & Docker Compose

--------------------------------------------------

FEATURES

- Upload PDF documents
- Automatic chunking and embedding
- Semantic search using FAISS
- Context-aware answer generation
- Redis caching for faster responses
- Metrics endpoint
- Fully containerized architecture

--------------------------------------------------

RUN LOCALLY

1. Create a .env file in the root directory with:

GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
REDIS_HOST=redis

2. Start the system:

docker compose up --build

3. Open in browser:

UI:
http://localhost:8501

API Docs:
http://localhost:8000/docs

Metrics:
http://localhost:8000/metrics

--------------------------------------------------

RESUME IMPACT

Designed and deployed a production-grade Retrieval-Augmented Generation (RAG) system using FastAPI, FAISS vector indexing, SentenceTransformers embeddings, Groq LLM integration, Redis caching, and Docker Compose multi-container orchestration.

--------------------------------------------------

Author:
Teja Nagendra
Master’s in Computer Science