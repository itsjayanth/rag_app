import uvicorn
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import logging
from contextlib import asynccontextmanager

from lang_chain_study.rag_query_service import RAGQueryService, RAGResponse
from config.settings import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

rag_service = RAGQueryService(
    gemini_api_key=settings.GEMINI_API_KEY,
    pinecone_api_key=settings.PINECONE_API_KEY,
    index_name=settings.PINECONE_INDEX_NAME or "store-policies-gemini",
    namespace=settings.PINECONE_NAMESPACE or "store-policies",
    top_k=settings.TOP_K_RESULTS or 5,
    min_similarity_score=settings.MIN_SIMILARITY_SCORE or 0.5
)

# Global RAG service instance
#rag_service: Optional[RAGQueryService] = None

#
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """
#     Lifespan context manager for FastAPI app.
#     Initializes RAG service on startup and cleans up on shutdown.
#     """
#     global rag_service
#
#     logger.info("🚀 Starting FastAPI application...")
#
#     try:
#         # Initialize RAG service once at startup
#         rag_service = RAGQueryService(
#             gemini_api_key=settings.GEMINI_API_KEY,
#             pinecone_api_key=settings.PINECONE_API_KEY,
#             index_name=settings.PINECONE_INDEX_NAME or "store-policies-gemini",
#             namespace=settings.PINECONE_NAMESPACE or "store-policies",
#             top_k=settings.TOP_K_RESULTS or 5,
#             min_similarity_score=settings.MIN_SIMILARITY_SCORE or 0.5
#         )
#         logger.info("✅ RAG Query Service initialized successfully")
#
#     except Exception as e:
#         logger.error(f"❌ Failed to initialize RAG service: {e}")
#         raise
#
#     yield
#
#     # Cleanup on shutdown
#     logger.info("👋 Shutting down FastAPI application...")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="RAG-Powered Q&A API",
    description="Retrieval-Augmented Generation API using Pinecone + Gemini + LangChain",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class AskRequest(BaseModel):
    """Request model for the /ask endpoint"""
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="User's question to be answered",
        example="What is the return policy for damaged items?"
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=10,
        description="Number of relevant chunks to retrieve (1-10)",
        example=5
    )
    min_score: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score threshold (0.0-1.0)",
        example=0.5
    )


class SourceInfo(BaseModel):
    """Source information for retrieved documents"""
    source: str
    confidence_score: float


class AskResponse(BaseModel):
    """Response model for the /ask endpoint"""
    response: str = Field(..., description="Generated answer from the LLM")
    query: str = Field(..., description="Original user query")
    sources: List[SourceInfo] = Field(..., description="Sources used to generate the answer")
    context_used: int = Field(..., description="Number of context chunks used")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    message: str
    rag_service_initialized: bool


# API Endpoints
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "RAG-Powered Q&A API",
        "version": "1.0.0",
        "endpoints": {
            "ask": "/ask (POST)",
            "health": "/health (GET)",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint to verify API and RAG service status
    """
    return HealthResponse(
        status="healthy" if rag_service else "unhealthy",
        message="RAG service is operational" if rag_service else "RAG service not initialized",
        rag_service_initialized=rag_service is not None
    )


@app.post("/ask", response_model=AskResponse, tags=["Q&A"])
async def ask_question(request: AskRequest):
    """
    Ask a question and get an AI-generated answer based on stored documents.

    This endpoint:
    1. Parses the user's query from the request
    2. Searches Pinecone vector database for relevant context
    3. Combines the query and context into a prompt
    4. Calls Gemini LLM via LangChain to generate an answer
    5. Returns the answer with source information

    Args:
        request: AskRequest containing the user's query and optional parameters

    Returns:
        AskResponse with the generated answer and source information

    Raises:
        HTTPException: If RAG service is not initialized or processing fails
    """
    # Validate RAG service is initialized
    if not rag_service:
        logger.error("RAG service not initialized")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not initialized. Please check server logs."
        )

    try:
        logger.info(f"📥 Received query: '{request.query}'")

        # Temporarily override settings if provided
        if request.top_k:
            rag_service.top_k = request.top_k
        if request.min_score:
            rag_service.min_similarity_score = request.min_score

        # Process query through RAG pipeline
        rag_response: RAGResponse = await rag_service.get_answer_from_query_async(request.query)

        # Build source information
        sources = [
            SourceInfo(
                source=source,
                confidence_score=round(score, 3)
            )
            for source, score in zip(rag_response.sources, rag_response.confidence_scores)
        ]

        logger.info(f"✅ Successfully processed query. Answer length: {len(rag_response.answer)} chars")

        # Return structured response
        return AskResponse(
            response=rag_response.answer,
            query=request.query,
            sources=sources,
            context_used=len(rag_response.context_chunks)
        )

    except Exception as e:
        logger.error(f"❌ Error processing query: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process query: {str(e)}"
        )


@app.post("/ask/simple", tags=["Q&A"])
async def ask_question_simple(request: AskRequest):
    if not rag_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not initialized"
        )

    try:
        logger.info(f"📥 Simple query: '{request.query}'")
        rag_response: RAGResponse = await rag_service.get_answer_from_query_async(request.query)
        return {"response": rag_response.answer}

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


# Error handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions"""
    logger.error(f"ValueError: {str(exc)}")
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=str(exc)
    )


if __name__ == '__main__':
    logger.info("🌟 Starting RAG API server...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8881,
        log_level="info"
    )
