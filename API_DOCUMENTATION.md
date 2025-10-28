# RAG API Documentation

## 🚀 FastAPI RAG-Powered Q&A System

A production-ready REST API that combines **Pinecone vector database**, **Gemini LLM**, and **LangChain** to provide intelligent question-answering based on your document corpus.

---

## 📋 Table of Contents
- [Quick Start](#quick-start)
- [API Endpoints](#api-endpoints)
- [Request/Response Examples](#request-response-examples)
- [Testing](#testing)
- [Architecture](#architecture)

---

## 🏁 Quick Start

### 1. Start the API Server

```bash
python main_api.py
```

The server will start on: `http://localhost:8881`

### 2. Access Interactive Documentation

FastAPI provides automatic interactive API docs:
- **Swagger UI**: http://localhost:8881/docs
- **ReDoc**: http://localhost:8881/redoc

---

## 🔌 API Endpoints

### 1. **GET /** - Root Endpoint
Returns API information and available endpoints.

**Response:**
```json
{
  "message": "RAG-Powered Q&A API",
  "version": "1.0.0",
  "endpoints": {
    "ask": "/ask (POST)",
    "health": "/health (GET)",
    "docs": "/docs"
  }
}
```

---

### 2. **GET /health** - Health Check
Verify API and RAG service status.

**Response:**
```json
{
  "status": "healthy",
  "message": "RAG service is operational",
  "rag_service_initialized": true
}
```

---

### 3. **POST /ask** - Ask Question (Full Response)
Main endpoint for asking questions with detailed response including sources.

#### Request Body:
```json
{
  "query": "What is the return policy for damaged items?",
  "top_k": 5,        // Optional: Number of chunks to retrieve (1-10)
  "min_score": 0.5   // Optional: Minimum similarity score (0.0-1.0)
}
```

#### Response:
```json
{
  "response": "Based on our return policy, damaged items can be returned within 30 days of purchase for a full refund...",
  "query": "What is the return policy for damaged items?",
  "sources": [
    {
      "source": "/path/to/return_policy.pdf",
      "confidence_score": 0.89
    },
    {
      "source": "/path/to/terms.pdf",
      "confidence_score": 0.76
    }
  ],
  "context_used": 5
}
```

#### Field Descriptions:
- **response**: Generated answer from Gemini LLM
- **query**: Original user query
- **sources**: List of source documents with confidence scores
- **context_used**: Number of document chunks used for context

---

### 4. **POST /ask/simple** - Ask Question (Simple Response)
Simplified endpoint that returns only the answer (no metadata).

#### Request Body:
```json
{
  "query": "How long does shipping take?"
}
```

#### Response:
```json
{
  "response": "Standard shipping typically takes 5-7 business days..."
}
```

---

## 📝 Request/Response Examples

### Example 1: Basic Query with cURL

```bash
curl -X POST "http://localhost:8881/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the return policy?"
  }'
```

### Example 2: Query with Custom Parameters

```bash
curl -X POST "http://localhost:8881/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What payment methods are accepted?",
    "top_k": 3,
    "min_score": 0.7
  }'
```

### Example 3: Using Python `requests`

```python
import requests

response = requests.post(
    "http://localhost:8881/ask",
    json={"query": "How do I cancel my order?"}
)

data = response.json()
print(f"Answer: {data['response']}")
print(f"Sources: {len(data['sources'])}")
```

### Example 4: Using JavaScript `fetch`

```javascript
fetch('http://localhost:8881/ask', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    query: 'What is the shipping policy?'
  })
})
.then(response => response.json())
.then(data => {
  console.log('Answer:', data.response);
  console.log('Sources:', data.sources);
});
```

---

## 🧪 Testing

### Automated Test Suite

Run the comprehensive test suite:

```bash
python test_api.py
```

This will test all endpoints with various queries.

### Interactive Mode

Test queries interactively:

```bash
python test_api.py interactive
```

Or:

```bash
python test_api.py -i
```

### Single Query from Command Line

```bash
python test_api.py "What is the return policy?"
```

---

## 🏗️ Architecture

### RAG Pipeline Flow

```
User Query
    ↓
1. Parse Request (FastAPI)
    ↓
2. Embed Query (Google Generative AI Embeddings)
    ↓
3. Search Vector DB (Pinecone)
    ↓
4. Retrieve Top K Chunks (with scores)
    ↓
5. Build Context String (combine chunks)
    ↓
6. Create Prompt (LangChain ChatPromptTemplate)
    ↓
7. Generate Answer (Gemini LLM via LangChain)
    ↓
8. Return Response (with sources & metadata)
```

### Technology Stack

- **FastAPI**: Modern async web framework
- **LangChain**: LLM orchestration framework
- **Pinecone**: Vector database for semantic search
- **Gemini**: Google's LLM for answer generation
- **Pydantic**: Data validation and serialization
- **Uvicorn**: ASGI server

---

## ⚙️ Configuration

Configure the API via environment variables in `.env`:

```bash
# API Keys
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key

# Pinecone Configuration
PINECONE_INDEX_NAME=store-policies-gemini
PINECONE_NAMESPACE=store-policies

# RAG Configuration
TOP_K_RESULTS=5
MIN_SIMILARITY_SCORE=0.5
```

---

## 🔒 Error Handling

### Error Response Format

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common HTTP Status Codes

- **200 OK**: Successful request
- **400 Bad Request**: Invalid input (e.g., empty query)
- **500 Internal Server Error**: Server-side error
- **503 Service Unavailable**: RAG service not initialized

---

## 📊 Response Times

Typical response times (depends on query complexity and document corpus):

- **Health Check**: < 10ms
- **Ask Query**: 1-3 seconds
  - Vector search: ~200-500ms
  - LLM generation: ~1-2s

---

## 🎯 Best Practices

1. **Query Length**: Keep queries concise (1-500 characters)
2. **Top K**: Use 3-5 chunks for most queries (balance context vs. noise)
3. **Min Score**: Set to 0.5-0.7 for quality results
4. **Rate Limiting**: Implement in production for API protection
5. **Caching**: Consider caching common queries
6. **Monitoring**: Log all queries for analysis and improvement

---

## 🚨 Troubleshooting

### Server Won't Start

**Problem**: `RAG service is not initialized`

**Solution**: Check that:
- Pinecone index exists and is accessible
- API keys are properly set in `.env`
- Required packages are installed

### No Results Returned

**Problem**: Empty sources array

**Solution**:
- Lower `min_score` threshold
- Check if documents are properly embedded in Pinecone
- Verify the namespace matches your document uploads

### Slow Responses

**Problem**: Queries taking > 5 seconds

**Solution**:
- Reduce `top_k` value
- Check Pinecone index performance
- Consider using a faster embedding model

---

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [Pinecone Documentation](https://docs.pinecone.io/)
- [Gemini API Documentation](https://ai.google.dev/docs)

---

## 📞 Support

For issues or questions:
1. Check the logs in the server console
2. Verify environment configuration
3. Test with the `/health` endpoint
4. Review error messages in the response

---

**Built with ❤️ using FastAPI, LangChain, Pinecone, and Gemini**

