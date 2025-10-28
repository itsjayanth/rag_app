# RAG Application - Learning Project

A modular Retrieval-Augmented Generation (RAG) system built with Python for learning purposes.

## 📁 Project Structure

```
rag_app/
├── llm/                    # LLM API integrations
│   ├── gemini_api.py      # Google Gemini API wrapper
│   └── openai_api.py      # OpenAI API wrapper
├── embeddings/            # Text embedding utilities
│   └── embed_utils.py     # Embedding generation and similarity
├── vector_db/             # Vector database operations
│   └── db_utils.py        # In-memory vector database
├── rag/                   # RAG pipeline
│   └── rag_pipeline.py    # Complete RAG implementation
├── config/                # Configuration management
│   └── settings.py        # Settings loaded from .env
├── tests/                 # Unit tests
│   ├── test_llm.py
│   ├── test_embeddings.py
│   └── test_vector_db.py
├── main.py                # CLI entry point
├── .env                   # Environment variables
└── requirements.txt       # Python dependencies
```

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit the `.env` file and add your API keys:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
OPENAI_API_KEY=your_actual_openai_api_key
```

### 3. Run the Application

**Test LLM API:**
```bash
python main.py test
```

**Test RAG Pipeline:**
```bash
python main.py rag
```

**Start Interactive Chatbot:**
```bash
python main.py chat
```

## 📚 Module Overview

### LLM Module (`llm/`)
- **gemini_api.py**: Wrapper for Google's Gemini API
- **openai_api.py**: Wrapper for OpenAI's API
- Both support text generation and context-based responses for RAG

### Embeddings Module (`embeddings/`)
- **embed_utils.py**: 
  - Generate embeddings for text
  - Calculate cosine similarity and Euclidean distance
  - Text chunking utilities
  - Find most similar vectors

### Vector Database Module (`vector_db/`)
- **db_utils.py**:
  - In-memory vector storage
  - Insert, query, and delete operations
  - Metadata filtering
  - Similarity search

### RAG Module (`rag/`)
- **rag_pipeline.py**:
  - Complete RAG pipeline
  - Document ingestion with chunking
  - Retrieval of relevant context
  - Answer generation with sources
  - Chat interface with history

### Configuration (`config/`)
- **settings.py**:
  - Load configuration from environment variables
  - Model and API settings
  - RAG parameters (chunk size, top-k, etc.)

## 🧪 Running Tests

```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_vector_db.py

# Run with coverage
python -m pytest --cov=. tests/
```

## 📖 Usage Examples

### Basic LLM Call

```python
from llm.gemini_api import GeminiAPI

api = GeminiAPI()
response = api.generate_text("Explain quantum computing")
print(response)
```

### Using the RAG Pipeline

```python
from rag.rag_pipeline import RAGPipeline

# Initialize pipeline
rag = RAGPipeline()

# Ingest documents
documents = [
    {'text': 'Your document text here...', 'metadata': {'source': 'doc1.txt'}}
]
rag.ingest_documents_batch(documents)

# Ask questions
result = rag.generate_answer("What is the main topic?")
print(result['answer'])
print(f"Sources: {result['sources']}")
```

### Vector Database Operations

```python
from vector_db.db_utils import VectorDB

db = VectorDB()

# Insert vectors
vector_id = db.insert([1.0, 2.0, 3.0], metadata={'text': 'Example'})

# Query similar vectors
results = db.query([1.1, 2.1, 3.0], top_k=5)
```

## 🔧 Configuration Options

Edit `.env` to customize:

- `DEFAULT_LLM_PROVIDER`: Choose between 'gemini' or 'openai'
- `CHUNK_SIZE`: Size of text chunks for embedding (default: 512)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 50)
- `TOP_K_RESULTS`: Number of results to retrieve (default: 5)

## 🎯 Learning Goals

This project demonstrates:

1. **LLM Integration**: Working with multiple LLM APIs
2. **Vector Embeddings**: Converting text to numerical representations
3. **Similarity Search**: Finding relevant documents
4. **RAG Pattern**: Combining retrieval and generation
5. **Modular Design**: Clean separation of concerns
6. **Testing**: Unit tests for each component
7. **Configuration Management**: Environment-based settings

## 🛠️ Next Steps

- [ ] Implement actual embedding API calls (currently uses placeholders)
- [ ] Add support for external vector databases (Pinecone, Chroma, etc.)
- [ ] Implement conversation memory for chat
- [ ] Add document preprocessing and cleaning
- [ ] Create web interface with Flask/FastAPI
- [ ] Add async/await for better performance
- [ ] Implement caching for embeddings
- [ ] Add logging and monitoring

## 📝 License

This is a learning project - feel free to use and modify as needed.

## 🤝 Contributing

This is a personal learning project, but suggestions and improvements are welcome!

