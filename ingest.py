from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Load PDF
loader = PyPDFLoader("documents/RAG_Notes.pdf")
documents = loader.load()

print("Pages loaded:", len(documents))


# Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print("Chunks created:", len(chunks))


# Create embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Store embeddings in Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("RAG database created successfully!")