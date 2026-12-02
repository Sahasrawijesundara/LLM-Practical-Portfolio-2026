

from io import BytesIO
import hashlib

from pypdf import PdfReader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Load embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding"
)

# Connect to ChromaDB
vector_store = Chroma(
    collection_name="university_docs",
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Load language model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Create RAG prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the following context.

Context:
{context}

Question:
{question}

Answer:
""")

def ask_question(question, source_id=None):

    search_filter = None

    if source_id:
        if isinstance(source_id, list):
            search_filter = {
                "source_id": {"$in": source_id}
            }
        else:
            search_filter = {
                "source_id": source_id
            }

    # Retrieve relevant documents
    results = vector_store.similarity_search(
        question,
        k=3,
        filter=search_filter
    )

    if not results:
        return "No relevant information found in the documents."

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    # Generate answer
    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content

def upload_pdf(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    source_id = hashlib.sha256(pdf_bytes).hexdigest()

    reader = PdfReader(BytesIO(pdf_bytes))

    documents = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text()

        if text and text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_id": source_id,
                        "source_name": uploaded_file.name,
                        "page": page_number + 1
                    }
                )
            )

    if not documents:
        raise ValueError("No readable text found in this PDF.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    ids = [
        f"{source_id}_{i}"
        for i in range(len(chunks))
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return source_id
