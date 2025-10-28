import os
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from langchain_core.documents import Document

from config.settings import settings


class DocumentEmbeddingService:
    """
    Service responsible for loading PDF documents from a directory,
    chunking them, creating embeddings, and storing them in Pinecone vector database.
    """

    def __init__(
        self,
        gemini_api_key: str,
        pinecone_api_key: str,
        embedding_model: str = "models/gemini-embedding-001",
        embedding_dimension: int = 3072,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize the Document Embedding Service.

        Args:
            gemini_api_key: API key for Google Generative AI
            pinecone_api_key: API key for Pinecone
            embedding_model: Gemini embedding model name
            embedding_dimension: Dimension of embeddings (3072 for gemini-embedding-001)
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between chunks
        """
        self.gemini_api_key = gemini_api_key
        self.pinecone_api_key = pinecone_api_key
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize Pinecone client
        self.pc = Pinecone(api_key=self.pinecone_api_key)

        # Initialize embeddings
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.embedding_model,
            google_api_key=self.gemini_api_key
        )

        print(f"✅ Document Embedding Service initialized")
        print(f"   - Embedding model: {self.embedding_model}")
        print(f"   - Embedding dimension: {self.embedding_dimension}")
        print(f"   - Chunk size: {self.chunk_size}, Overlap: {self.chunk_overlap}")

    def load_pdf_from_path(self, pdf_path: str) -> List[Document]:
        """
        Load a single PDF document from a file path.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of loaded documents
        """
        print(f"📄 Loading PDF from: {pdf_path}")

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        print(f"✅ Loaded {len(documents)} pages from {Path(pdf_path).name}")
        return documents

    def load_pdfs_from_directory(self, directory_path: str) -> List[Document]:
        """
        Load all PDF documents from a directory.

        Args:
            directory_path: Path to the directory containing PDF files

        Returns:
            List of loaded documents from all PDFs
        """
        print(f"📁 Loading PDFs from directory: {directory_path}")

        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        # Use DirectoryLoader to load all PDFs
        loader = DirectoryLoader(
            directory_path,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True
        )
        documents = loader.load()

        # Count unique files
        unique_files = set(doc.metadata.get('source', '') for doc in documents)

        print(f"✅ Loaded {len(documents)} pages from {len(unique_files)} PDF files")
        return documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks for embedding.

        Args:
            documents: List of documents to split

        Returns:
            List of chunked documents
        """
        print(f"✂️  Splitting documents into chunks (size={self.chunk_size}, overlap={self.chunk_overlap})")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

        docs = splitter.split_documents(documents)
        print(f"✅ Split into {len(docs)} chunks")
        return docs

    def create_or_connect_index(self, index_name: str) -> any:
        """
        Create a new Pinecone index or connect to an existing one.

        Args:
            index_name: Name of the Pinecone index

        Returns:
            Pinecone index object
        """
        print(f"🔌 Connecting to Pinecone index: {index_name}")

        # Check if index exists, if not create it
        if not self.pc.has_index(index_name):
            print(f"📦 Creating new Pinecone index: {index_name}")
            print(f"   - Dimension: {self.embedding_dimension}")
            print(f"   - Metric: cosine")
            print(f"   - Region: us-east-1")

            self.pc.create_index(
                name=index_name,
                dimension=self.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            print(f"✅ Index '{index_name}' created successfully")
        else:
            print(f"✅ Connected to existing index: {index_name}")

        index = self.pc.Index(index_name)
        return index

    def upsert_documents(
        self,
        docs: List[Document],
        index_name: str,
        namespace: Optional[str] = None
    ) -> PineconeVectorStore:
        """
        Embed documents and upsert them to Pinecone vector database.

        Args:
            docs: List of document chunks to embed and store
            index_name: Name of the Pinecone index
            namespace: Optional namespace for organizing vectors

        Returns:
            PineconeVectorStore instance
        """
        print(f"📤 Upserting {len(docs)} documents to Pinecone index: {index_name}")
        if namespace:
            print(f"   - Namespace: {namespace}")

        # Get or create the index
        index = self.create_or_connect_index(index_name)

        # Create vector store with the index object
        vectorstore = PineconeVectorStore(
            index=index,
            embedding=self.embeddings,
            namespace=namespace
        )

        # Add documents to the vector store
        vectorstore.add_documents(documents=docs)

        print(f"✅ Successfully embedded and upserted {len(docs)} chunks to Pinecone")
        return vectorstore

    def process_pdf_file(
        self,
        pdf_path: str,
        index_name: str,
        namespace: Optional[str] = None
    ) -> PineconeVectorStore:
        """
        Complete pipeline: Load a single PDF, chunk, embed, and store in Pinecone.

        Args:
            pdf_path: Path to the PDF file
            index_name: Name of the Pinecone index
            namespace: Optional namespace for organizing vectors

        Returns:
            PineconeVectorStore instance
        """
        print("=" * 70)
        print("🚀 Starting Document Embedding Pipeline (Single PDF)")
        print("=" * 70)

        # Step 1: Load PDF
        documents = self.load_pdf_from_path(pdf_path)

        # Step 2: Chunk documents
        docs = self.chunk_documents(documents)

        # Step 3: Upsert to Pinecone
        vectorstore = self.upsert_documents(docs, index_name, namespace)

        print("=" * 70)
        print("🎉 Document Embedding Pipeline completed successfully!")
        print("=" * 70)

        return vectorstore

    def process_pdf_directory(
        self,
        directory_path: str,
        index_name: str,
        namespace: Optional[str] = None
    ) -> PineconeVectorStore:
        """
        Complete pipeline: Load all PDFs from directory, chunk, embed, and store in Pinecone.

        Args:
            directory_path: Path to the directory containing PDF files
            index_name: Name of the Pinecone index
            namespace: Optional namespace for organizing vectors

        Returns:
            PineconeVectorStore instance
        """
        print("=" * 70)
        print("🚀 Starting Document Embedding Pipeline (Directory)")
        print("=" * 70)

        # Step 1: Load all PDFs from directory
        documents = self.load_pdfs_from_directory(directory_path)

        # Step 2: Chunk documents
        docs = self.chunk_documents(documents)

        # Step 3: Upsert to Pinecone
        vectorstore = self.upsert_documents(docs, index_name, namespace)

        print("=" * 70)
        print("🎉 Document Embedding Pipeline completed successfully!")
        print("=" * 70)

        return vectorstore


# Example usage
if __name__ == "__main__":
    # Initialize the service
    service = DocumentEmbeddingService(
        gemini_api_key=settings.GEMINI_API_KEY,
        pinecone_api_key=settings.PINECONE_API_KEY,
        embedding_model="models/gemini-embedding-001",
        embedding_dimension=3072,
        chunk_size=1000,
        chunk_overlap=200
    )

    # Example 1: Process a single PDF file
    # pdf_file_path = "/Users/JMM9/Documents/projects/ai_specifics/rag_app/rag_data/test_data.pdf"
    # vectorstore = service.process_pdf_file(
    #     pdf_path=pdf_file_path,
    #     index_name="store-policies-gemini",
    #     namespace="test-data"
    # )

    # Example 2: Process all PDFs in a directory
    directory_path = "/Users/JMM9/Documents/projects/ai_specifics/rag_app/rag_data"
    vectorstore = service.process_pdf_directory(
        directory_path=directory_path,
        index_name="store-policies-gemini",
        namespace="store-policies"
    )
