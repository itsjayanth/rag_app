# RAG Application - Pinecone + Google Gemini

A complete **Retrieval-Augmented Generation (RAG)** system using **Pinecone** vector database and **Google Gemini** LLM.

## 🎯 Features

- **Semantic Search**: Find relevant information using Pinecone's vector database
- **Smart Filtering**: Only use chunks with >50% similarity score
- **Context-Aware Answers**: Generate accurate answers using Gemini LLM with retrieved context
- **Clean Architecture**: Modular, reusable functions
- **Interactive Mode**: Ask questions in real-time

## 🏗️ Architecture

```
User Query
    ↓
1. Search Pinecone Vector DB (Top 3 chunks with >50% similarity)
    ↓
2. Retrieve & Filter Results
    ↓
3. Combine Context + Query
    ↓
4. Generate Answer with Gemini LLM
    ↓
5. Return Answer
```

## 📦 Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## ⚙️ Configuration

Create a `.env` file in the project root:

```env
# Required API Keys
PINECONE_API_KEY=your_pinecone_api_key
GEMINI_API_KEY=your_gemini_api_key

# Pinecone Configuration
PINECONE_INDEX_NAME=rag-app
PINECONE_NAMESPACE=example-namespace

# Model Configuration
GEMINI_MODEL=gemini-2.5-flash
DEFAULT_LLM_PROVIDER=gemini

# RAG Configuration
TOP_K_RESULTS=3
MIN_SIMILARITY_SCORE=0.5
```

## 🚀 Quick Start

### 1. Load Sample Data (First Time Only)

```python
from vector_db.db_utils import upsert_apple_data

# Upload sample apple data to Pinecone
upsert_apple_data()
```

### 2. Run Interactive RAG Application

```bash
python rag_example.py
```

### 3. Use RAG Pipeline Programmatically

```python
from rag.rag_pipeline import RAGPipeline

# Initialize pipeline
rag = RAGPipeline(
    top_k=3,          # Retrieve top 3 chunks
    min_score=0.5     # Only use chunks >50% similarity
)

# Ask a question
query = "What are the health benefits of apples?"
result = rag.query(query, verbose=True)

print(result['answer'])
```

## 📖 Usage Examples

### Simple Function Call

```python
from rag.rag_pipeline import generate_answer

# Get answer in one line
answer = generate_answer(
    "How do apples help with digestion?",
    top_k=3,
    min_score=0.5,
    verbose=True
)
print(answer)
```

### Search Vector DB Only

```python
from rag.rag_pipeline import search_vector_db

# Just search without generating answer
chunks = search_vector_db(
    "digestive health benefits",
    top_k=5,
    min_score=0.5
)

for chunk in chunks:
    print(f"{chunk['text']} (Score: {chunk['score']})")
```

### Custom RAG Pipeline

```python
from rag.rag_pipeline import RAGPipeline

# Custom configuration
rag = RAGPipeline(
    top_k=5,           # More results
    min_score=0.3,     # Lower threshold
    model_name="gemini-2.5-flash"
)

# Process query
result = rag.query("Where did apples originate?", verbose=False)

print(f"Answer: {result['answer']}")
print(f"Used {result['num_chunks_retrieved']} context chunks")
```

## 🧩 Core Functions

### `search_vector_db(query: str) -> List[Dict]`

Search Pinecone for semantically similar chunks.

**Returns:** List of chunks with text, score, category, and ID

### `generate_answer(query: str) -> str`

Complete RAG pipeline returning just the answer.

**Returns:** Generated answer string

### `RAGPipeline.query(query: str, verbose: bool) -> Dict`

Full RAG pipeline with detailed results.

**Returns:** Dictionary with answer, context chunks, and metadata

## 📊 How It Works

### Step 1: Semantic Search
```python
# Query: "What are the health benefits of apples?"
# Searches Pinecone and finds top 3 similar chunks
chunks = rag.search_vector_db(query)
```

### Step 2: Filter by Similarity
```python
# Only keeps chunks with score >= 0.5 (50% similarity)
if chunk['score'] >= 0.5:
    use_chunk()
else:
    discard_chunk()
```

### Step 3: Combine Context
```python
# Combines retrieved chunks into context
context = """
[Source 1] (Relevance: 85.5%)
Apples are a great source of dietary fiber...

[Source 2] (Relevance: 72.3%)
Rich in vitamin C and other antioxidants...
"""
```

### Step 4: Generate Answer
```python
# Sends context + query to Gemini LLM
prompt = f"""
Context: {context}
Question: {query}
Answer based only on the context provided.
"""

answer = gemini.generate(prompt)
```

## 🔧 Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `top_k` | 3 | Number of chunks to retrieve |
| `min_score` | 0.5 | Minimum similarity threshold (0-1) |
| `namespace` | "example-namespace" | Pinecone namespace |
| `model_name` | "gemini-2.5-flash" | Gemini model to use |

## 📁 Project Structure

```
rag_app/
├── rag/
│   ├── rag_pipeline.py      # Main RAG pipeline
├── vector_db/
│   ├── db_utils.py          # Pinecone utilities
├── llm/
│   ├── gemini_api.py        # Gemini integration
├── config/
│   ├── settings.py          # Configuration management
├── rag_example.py           # Interactive example
├── requirements.txt
└── README.md
```

## 🎓 Example Queries

Try these questions with the sample apple data:

- "What are the health benefits of eating apples?"
- "How do apples help with digestion?"
- "Where did apples originate from?"
- "Can apples help with diabetes?"
- "What vitamins are in apples?"

## 🔍 Similarity Threshold

The system only uses context chunks with **>50% similarity**:

- ✅ **Score >= 0.5**: Context is used for answer generation
- ❌ **Score < 0.5**: "No sufficient similarity found"

You can adjust this threshold:

```python
rag = RAGPipeline(min_score=0.3)  # 30% threshold
rag = RAGPipeline(min_score=0.7)  # 70% threshold
```

## 🛠️ Advanced Usage

### Batch Processing

```python
queries = [
    "What are apple health benefits?",
    "Where do apples come from?",
    "How many apple varieties exist?"
]

for query in queries:
    result = rag.query(query, verbose=False)
    print(f"Q: {query}")
    print(f"A: {result['answer']}\n")
```

### Custom Data Ingestion

```python
from vector_db.db_utils import index

# Add your own data
records = [
    {
        "_id": "doc1",
        "text": "Your document text here",
        "category": "custom",
    }
]

index.upsert_records("your-namespace", records)
```

## 📝 Notes

- First time setup: Uncomment `upsert_apple_data()` to load sample data
- API keys must be set in `.env` file
- Pinecone index must exist before running
- Requires Python 3.10+

## 🤝 Contributing

Feel free to extend this RAG system with:
- Additional data sources
- Different embedding models
- Alternative LLM providers (OpenAI, etc.)
- Enhanced prompt engineering

## 📄 License

MIT License

