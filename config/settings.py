"""Configuration settings loaded from environment variables."""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent / '.env'
load_dotenv(dotenv_path=env_path)


class Settings:
    """Application settings."""

    # API Keys
    GEMINI_API_KEY: Optional[str] = os.getenv('GEMINI_API_KEY')
    OPENAI_API_KEY: Optional[str] = os.getenv('OPENAI_API_KEY')

    # Model Configuration
    DEFAULT_LLM_PROVIDER: str = os.getenv('DEFAULT_LLM_PROVIDER', 'gemini')
    GEMINI_MODEL: str = os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')
    OPENAI_MODEL: str = os.getenv('OPENAI_MODEL', 'gpt-4')
    EMBEDDING_MODEL: str = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')

    # RAG Configuration
    CHUNK_SIZE: int = int(os.getenv('CHUNK_SIZE', '512'))
    CHUNK_OVERLAP: int = int(os.getenv('CHUNK_OVERLAP', '50'))
    TOP_K_RESULTS: int = int(os.getenv('TOP_K_RESULTS', '5'))
    MIN_SIMILARITY_SCORE: float = float(os.getenv('MIN_SIMILARITY_SCORE', '0.5'))

    # Vector Database Configuration
    VECTOR_DB_TYPE: str = os.getenv('VECTOR_DB_TYPE', 'in_memory')
    PINECONE_API_KEY: Optional[str] = os.getenv('PINECONE_API_KEY')
    PINECONE_INDEX_NAME: str = os.getenv('PINECONE_INDEX_NAME', 'store-policies-gemini')
    PINECONE_NAMESPACE: str = os.getenv('PINECONE_NAMESPACE', 'store-policies')

    @classmethod
    def validate(cls) -> bool:
        """
        Validate that required settings are present.

        Returns:
            True if valid, raises ValueError otherwise
        """
        errors = []

        if cls.DEFAULT_LLM_PROVIDER == 'gemini' and not cls.GEMINI_API_KEY:
            errors.append("GEMINI_API_KEY is required when using Gemini")

        if cls.DEFAULT_LLM_PROVIDER == 'openai' and not cls.OPENAI_API_KEY:
            errors.append("OPENAI_API_KEY is required when using OpenAI")

        if errors:
            raise ValueError(f"Configuration errors: {', '.join(errors)}")

        return True

    @classmethod
    def display(cls):
        """Display current configuration (hiding API keys)."""
        print("=== RAG Application Settings ===")
        print(f"LLM Provider: {cls.DEFAULT_LLM_PROVIDER}")
        print(f"Gemini Model: {cls.GEMINI_MODEL}")
        print(f"OpenAI Model: {cls.OPENAI_MODEL}")
        print(f"Embedding Model: {cls.EMBEDDING_MODEL}")
        print(f"Chunk Size: {cls.CHUNK_SIZE}")
        print(f"Chunk Overlap: {cls.CHUNK_OVERLAP}")
        print(f"Top K Results: {cls.TOP_K_RESULTS}")
        print(f"Vector DB Type: {cls.VECTOR_DB_TYPE}")
        print(f"Gemini API Key: {'Set' if cls.GEMINI_API_KEY else 'Not Set'}")
        print(f"OpenAI API Key: {'Set' if cls.OPENAI_API_KEY else 'Not Set'}")
        print("=" * 32)


# Create a singleton instance
settings = Settings()
