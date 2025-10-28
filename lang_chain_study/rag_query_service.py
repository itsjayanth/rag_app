"""
RAG Query Service - Retrieval-Augmented Generation Pipeline
Combines Pinecone vector search with Gemini LLM for contextual Q&A
"""

import os
from typing import List, Optional
from dataclasses import dataclass

from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from pinecone import Pinecone

from lang_chain_study.gemini_llm import llm
from config.settings import settings


@dataclass
class RAGResponse:
    """Structure for RAG query response"""
    answer: str
    context_chunks: List[str]
    sources: List[str]
    confidence_scores: List[float]


class RAGQueryService:
    """
    Service responsible for handling RAG queries:
    1. Embed user query
    2. Search Pinecone for relevant chunks
    3. Build contextual prompt
    4. Generate answer using Gemini LLM
    """

    def __init__(
        self,
        gemini_api_key: str,
        pinecone_api_key: str,
        index_name: str,
        namespace: Optional[str] = None,
        embedding_model: str = "models/gemini-embedding-001",
        top_k: int = 5,
        min_similarity_score: float = 0.5
    ):
        """
        Initialize the RAG Query Service.

        Args:
            gemini_api_key: API key for Google Generative AI
            pinecone_api_key: API key for Pinecone
            index_name: Name of the Pinecone index to query
            namespace: Optional namespace for organizing vectors
            embedding_model: Gemini embedding model name
            top_k: Number of top matching chunks to retrieve
            min_similarity_score: Minimum similarity score threshold
        """
        self.gemini_api_key = gemini_api_key
        self.pinecone_api_key = pinecone_api_key
        self.index_name = index_name
        self.namespace = namespace
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.min_similarity_score = min_similarity_score

        # Initialize Pinecone client
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.index = self.pc.Index(self.index_name)

        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.embedding_model,
            google_api_key=self.gemini_api_key
        )

        # Initialize vector store
        self.vectorstore = PineconeVectorStore(
            index=self.index,
            embedding=self.embeddings,
            namespace=self.namespace
        )

        # Define RAG prompt template
        self.prompt_template = self._create_rag_prompt_template()

        print(f"✅ RAG Query Service initialized")
        print(f"   - Index: {self.index_name}")
        print(f"   - Namespace: {self.namespace or 'default'}")
        print(f"   - Top K: {self.top_k}")
        print(f"   - Min similarity score: {self.min_similarity_score}")

    def _create_rag_prompt_template(self) -> ChatPromptTemplate:
        """
        Create a RAG-specific prompt template for the LLM.

        Returns:
            ChatPromptTemplate for RAG queries
        """
        system_template = """You are an intelligent customer support assistant for an e-commerce store.
Your job is to answer customer questions based on the provided store policy documents.

INSTRUCTIONS:
- Use ONLY the context provided below to answer the question
- If the context doesn't contain enough information, say "I don't have enough information to answer that question based on our store policies."
- Be concise, accurate, and helpful
- If relevant, cite specific policy sections
- Maintain a friendly and professional tone

CONTEXT:
{context}

Now answer the customer's question based on the above context."""

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_template),
            ("user", "{question}")
        ])

        return prompt_template

    def search_vector_db(self, query: str) -> List[Document]:
        """
        Search Pinecone vector database for relevant document chunks.

        Args:
            query: User's question/query

        Returns:
            List of matching Document objects with content and metadata
        """
        print(f"🔍 Searching vector database for: '{query}'")

        # Perform similarity search
        docs = self.vectorstore.similarity_search_with_score(
            query,
            k=self.top_k,
            namespace=self.namespace
        )

        # Filter by minimum similarity score
        filtered_docs = [
            (doc, score) for doc, score in docs
            if score >= self.min_similarity_score
        ]

        if not filtered_docs:
            print(f"⚠️  No documents found with similarity score >= {self.min_similarity_score}")
            return []

        print(f"✅ Found {len(filtered_docs)} relevant chunks")
        for i, (doc, score) in enumerate(filtered_docs, 1):
            source = doc.metadata.get('source', 'Unknown')
            print(f"   {i}. Score: {score:.3f} | Source: {os.path.basename(source)}")

        # Return just the documents (without scores)
        return [doc for doc, score in filtered_docs]

    def build_context_string(self, documents: List[Document]) -> str:
        """
        Combine retrieved documents into a single context string.

        Args:
            documents: List of Document objects

        Returns:
            Formatted context string
        """
        if not documents:
            return "No relevant context found."

        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('source', 'Unknown')
            page = doc.metadata.get('page', 'N/A')
            content = doc.page_content.strip()

            context_parts.append(
                f"[Document {i} - Source: {os.path.basename(source)}, Page: {page}]\n{content}"
            )

        context = "\n\n---\n\n".join(context_parts)
        print(f"📝 Built context from {len(documents)} chunks ({len(context)} chars)")
        return context

    def build_prompt_with_context(self, query: str, context: str) -> any:
        """
        Build the final prompt combining user query and retrieved context.

        Args:
            query: User's question
            context: Context string from retrieved documents

        Returns:
            Formatted prompt ready for LLM
        """
        prompt = self.prompt_template.invoke({
            "context": context,
            "question": query
        })
        return prompt

    def generate_answer(self, prompt: any) -> str:
        """
        Call Gemini LLM to generate the final answer.

        Args:
            prompt: Formatted prompt with context and question

        Returns:
            Generated answer string
        """
        print(f"🤖 Generating answer with Gemini LLM...")

        response = llm.invoke(prompt)
        answer = response.content

        print(f"✅ Answer generated ({len(answer)} chars)")
        return answer

    def get_answer_from_query(self, user_query: str) -> RAGResponse:
        """
        Complete RAG pipeline: retrieve context and generate answer.

        Args:
            user_query: The user's question

        Returns:
            RAGResponse containing answer, context chunks, sources, and scores
        """
        print("=" * 70)
        print(f"🚀 RAG Query Pipeline Started")
        print(f"📥 Query: {user_query}")
        print("=" * 70)

        print(self.namespace)

        # Step 1: Search vector database
        docs_with_scores = self.vectorstore.similarity_search_with_score(
            user_query,
            k=self.top_k,
            namespace=self.namespace
        )

        # Filter by minimum similarity score
        filtered_docs = [
            (doc, score) for doc, score in docs_with_scores
            if score >= self.min_similarity_score
        ]

        if not filtered_docs:
            print(f"⚠️  No relevant context found")
            return RAGResponse(
                answer="I don't have enough information to answer that question based on our store policies.",
                context_chunks=[],
                sources=[],
                confidence_scores=[]
            )

        documents = [doc for doc, score in filtered_docs]
        scores = [float(score) for doc, score in filtered_docs]

        print(f"✅ Retrieved {len(documents)} relevant chunks")

        # Step 2: Build context string
        context = self.build_context_string(documents)

        # Step 3: Build prompt
        prompt = self.build_prompt_with_context(user_query, context)

        # Step 4: Generate answer
        answer = self.generate_answer(prompt)

        # Extract context chunks and sources
        context_chunks = [doc.page_content for doc in documents]
        sources = [doc.metadata.get('source', 'Unknown') for doc in documents]

        print("=" * 70)
        print("🎉 RAG Query Pipeline Completed Successfully!")
        print("=" * 70)

        return RAGResponse(
            answer=answer,
            context_chunks=context_chunks,
            sources=sources,
            confidence_scores=scores
        )

    async def get_answer_from_query_async(self, user_query: str) -> RAGResponse:
        """
        Async version of get_answer_from_query for FastAPI integration.

        Args:
            user_query: The user's question

        Returns:
            RAGResponse containing answer, context chunks, sources, and scores
        """
        # For now, wrap sync version (can be optimized with async LangChain methods)
        return self.get_answer_from_query(user_query)


# Convenience function for quick queries
def get_answer_from_query(
    user_query: str,
    index_name: str = "store-policies-gemini",
    namespace: str = "store-policies",
    top_k: int = 5
) -> RAGResponse:
    """
    Convenience function to quickly get an answer from a query.

    Args:
        user_query: The user's question
        index_name: Pinecone index name
        namespace: Pinecone namespace
        top_k: Number of top chunks to retrieve

    Returns:
        RAGResponse with answer and context
    """
    service = RAGQueryService(
        gemini_api_key=settings.GEMINI_API_KEY,
        pinecone_api_key=settings.PINECONE_API_KEY,
        index_name=index_name,
        namespace=namespace,
        top_k=top_k
    )

    return service.get_answer_from_query(user_query)


# Example usage
if __name__ == "__main__":
    # Initialize the RAG service
    rag_service = RAGQueryService(
        gemini_api_key=settings.GEMINI_API_KEY,
        pinecone_api_key=settings.PINECONE_API_KEY,
        index_name="store-policies-gemini",
        namespace="store-policies",
        top_k=5,
        min_similarity_score=0.5
    )

    # Example queries
    test_queries = [
        "What is the return policy for damaged items?",
        # "How long does shipping take?",
        # "What payment methods do you accept?",
        # "Can I cancel my order after placing it?",
    ]

    for query in test_queries:
        print("\n" + "🔹" * 35)
        response = rag_service.get_answer_from_query(query)

        print(f"\n📊 RESULTS:")
        print(f"\n❓ Question: {query}")
        print(f"\n💡 Answer:\n{response.answer}")
        print(f"\n📚 Sources used: {len(response.sources)}")
        for i, (source, score) in enumerate(zip(response.sources, response.confidence_scores), 1):
            print(f"   {i}. {os.path.basename(source)} (score: {score:.3f})")
        print("\n" + "🔹" * 35)
