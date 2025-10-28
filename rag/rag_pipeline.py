"""
RAG Pipeline using Pinecone Vector DB and Google Gemini LLM.

This module provides a complete RAG (Retrieval-Augmented Generation) pipeline:
1. Search Pinecone for semantically similar chunks
2. Retrieve top-k results above similarity threshold
3. Combine context and query
4. Generate answer using Gemini LLM
"""

from typing import List, Dict, Optional
from pinecone import Pinecone
from google import genai
from config.settings import settings


class RAGPipeline:
    """RAG Pipeline for question answering using vector search and LLM."""

    def __init__(
        self,
        pinecone_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        index_name: Optional[str] = None,
        namespace: Optional[str] = None,
        model_name: Optional[str] = None,
        top_k: int = 3,
        min_score: float = 0.5
    ):
        """
        Initialize RAG Pipeline.

        Args:
            pinecone_api_key: Pinecone API key (defaults to settings)
            gemini_api_key: Gemini API key (defaults to settings)
            index_name: Pinecone index name (defaults to settings)
            namespace: Pinecone namespace (defaults to settings)
            model_name: Gemini model name (defaults to settings)
            top_k: Number of top results to retrieve (default: 3)
            min_score: Minimum similarity score threshold (default: 0.5)
        """
        # Initialize Pinecone
        self.pc = Pinecone(api_key=pinecone_api_key or settings.PINECONE_API_KEY)
        self.index = self.pc.Index(index_name or settings.PINECONE_INDEX_NAME)
        self.namespace = namespace or settings.PINECONE_NAMESPACE

        # Initialize Gemini
        self.gemini_client = genai.Client(api_key=gemini_api_key or settings.GEMINI_API_KEY)
        self.model_name = model_name or settings.GEMINI_MODEL

        # RAG configuration
        self.top_k = top_k
        self.min_score = min_score

    def search_vector_db(self, query: str) -> List[Dict]:
        """
        Search Pinecone vector database for semantically similar chunks.

        Args:
            query: User's search query

        Returns:
            List of relevant chunks with metadata and scores
        """
        # Perform semantic search
        results = self.index.search(
            namespace=self.namespace,
            query={
                "top_k": self.top_k,
                "inputs": {
                    'text': query
                }
            }
        )

        # Extract and filter results by minimum score
        retrieved_chunks = []
        if "result" in results and "hits" in results["result"]:
            for hit in results["result"]["hits"]:
                score = hit.get("_score", 0)

                # Only include results above threshold
                if score >= self.min_score:
                    chunk_data = {
                        "text": hit.get("fields", {}).get("text", hit.get("fields", {}).get("chunk_text", "")),
                        "category": hit.get("fields", {}).get("category", "unknown"),
                        "score": score,
                        "id": hit.get("_id", "")
                    }
                    retrieved_chunks.append(chunk_data)

        return retrieved_chunks

    def generate_answer(self, query: str, context_chunks: List[Dict]) -> str:
        """
        Generate answer using Gemini LLM with retrieved context.

        Args:
            query: User's question
            context_chunks: List of retrieved context chunks

        Returns:
            Generated answer from Gemini
        """
        # Check if we have context
        if not context_chunks:
            return "I don't have enough relevant information to answer that question. Please try a different query."

        # Combine context chunks into a single context string
        context_text = "\n\n".join([
            f"[Source {i+1}] (Relevance: {chunk['score']:.2%})\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        ])

        # Create prompt with context and query
        prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided context.

Context:
{context_text}

User Question: {query}

Instructions:
- Answer the question using ONLY the information provided in the context above
- If the context doesn't contain enough information to fully answer the question, say so
- Be concise and accurate
- Cite which source(s) you used if relevant

Answer:"""

        # Call Gemini API
        try:
            print(f"Generating answer: {prompt}")
            response = self.gemini_client.models.generate_content(
                model=self.model_name,
                contents=prompt
            )
            return response.text
        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def query(self, user_query: str, verbose: bool = False) -> Dict:
        """
        Complete RAG pipeline: search vector DB and generate answer.

        Args:
            user_query: User's question
            verbose: Whether to print detailed information

        Returns:
            Dictionary containing answer, context chunks, and metadata
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"RAG Pipeline - Processing Query")
            print(f"{'='*80}")
            print(f"Query: {user_query}\n")

        # Step 1: Search vector database
        if verbose:
            print(f"Step 1: Searching vector database for top {self.top_k} similar chunks...")

        context_chunks = self.search_vector_db(user_query)

        if verbose:
            print(f"Found {len(context_chunks)} relevant chunks above {self.min_score:.0%} similarity threshold\n")
            if context_chunks:
                print("Retrieved Context:")
                print("-" * 80)
                for i, chunk in enumerate(context_chunks, 1):
                    print(f"Chunk {i}: (Score: {chunk['score']:.4f} / {chunk['score']*100:.2f}%)")
                    print(f"Category: {chunk['category']}")
                    print(f"Text: {chunk['text'][:200]}...")
                    print("-" * 80)

        # Step 2: Generate answer using LLM
        if verbose:
            print(f"\nStep 2: Generating answer using {self.model_name}...")

        answer = self.generate_answer(user_query, context_chunks)

        if verbose:
            print(f"\n{'='*80}")
            print("Generated Answer:")
            print(f"{'='*80}")
            print(answer)
            print(f"{'='*80}\n")

        # Return complete result
        return {
            "query": user_query,
            "answer": answer,
            "context_chunks": context_chunks,
            "num_chunks_retrieved": len(context_chunks),
            "model": self.model_name
        }


# Convenience functions for simple usage
def search_vector_db(query: str, top_k: int = 3, min_score: float = 0.5) -> List[Dict]:
    """
    Simple function to search vector database.

    Args:
        query: Search query
        top_k: Number of results to retrieve
        min_score: Minimum similarity score threshold

    Returns:
        List of relevant chunks
    """
    pipeline = RAGPipeline(top_k=top_k, min_score=min_score)
    return pipeline.search_vector_db(query)


def generate_answer(query: str, top_k: int = 3, min_score: float = 0.5, verbose: bool = False) -> str:
    """
    Simple function to generate answer using RAG pipeline.

    Args:
        query: User's question
        top_k: Number of context chunks to retrieve
        min_score: Minimum similarity score threshold
        verbose: Whether to print detailed information

    Returns:
        Generated answer
    """
    pipeline = RAGPipeline(top_k=top_k, min_score=min_score)
    result = pipeline.query(query, verbose=verbose)
    return result["answer"]


if __name__ == "__main__":
    """Example usage of RAG pipeline."""

    # Initialize pipeline
    print("Initializing RAG Pipeline...")
    rag = RAGPipeline(top_k=3, min_score=0.5)

    # Example queries
    queries = [
        "What are the health benefits of eating apples?",
        "How do apples help with digestion?",
        "Where did apples originate from?",
    ]

    # Process each query
    for query in queries:
        result = rag.query(query, verbose=True)
        print("\n" + "="*80 + "\n")

