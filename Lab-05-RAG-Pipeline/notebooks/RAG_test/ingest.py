
import os
import glob

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# PDF folder
pdf_files = glob.glob("data/*.pdf")

if not pdf_files:
    print("No PDF files found in the data folder.")
    exit()

# Load PDF documents
documents = []

for pdf_file in pdf_files:
    loader = PyMuPDFLoader(pdf_file)
    documents.extend(loader.load())
    print("Loaded:", pdf_file)

print("Total pages:", len(documents))

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# Create embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding"
)

# Store chunks in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db",
    collection_name="university_docs"
)

print("PDF documents successfully stored in ChromaDB!")
