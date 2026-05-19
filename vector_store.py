import chromadb
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
import uuid
import os
from dotenv import load_dotenv

load_dotenv()


class VectorStoreManager:
    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GEMINI_API_KEY")
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " "]
        )
        self.vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings
        )

    def add_document(self, file_path: str, filename: str) -> str:
        """Load, chunk, embed, and store a document."""
        # Load based on file type
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)

        docs = loader.load()

        # Add filename metadata to all chunks
        for doc in docs:
            doc.metadata["filename"] = filename

        # Split into chunks
        chunks = self.text_splitter.split_documents(docs)

        # Generate a unique doc ID
        doc_id = str(uuid.uuid4())[:8]
        for chunk in chunks:
            chunk.metadata["doc_id"] = doc_id

        # Add to ChromaDB
        self.vector_store.add_documents(chunks)

        return doc_id

    def get_retriever(self, k: int = 4):
        """Return a retriever for use in LangChain chains."""
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
