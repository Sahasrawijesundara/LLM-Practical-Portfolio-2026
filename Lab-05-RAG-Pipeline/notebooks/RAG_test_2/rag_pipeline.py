
from io import BytesIO
import hashlib

from pypdf import PdfReader

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. EMBEDDING MODEL
# ==========================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)


# ==========================================
# 2. CHROMADB CONFIGURATION
# ==========================================

vector_store = Chroma(
    collection_name="university_docs_nomic",
    persist_directory="chroma_db_nomic",
    embedding_function=embeddings
)


# ==========================================
# 3. LANGUAGE MODEL
# ==========================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# ==========================================
# 4. TEXT SPLITTER
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


# ==========================================
# 5. RAG PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_template("""
You are a University Knowledge Assistant.

Answer the question using ONLY the information
provided in the retrieved document context.

Instructions:

1. Do not use general knowledge.
2. Do not invent information.
3. Give a clear and direct answer.
4. Preserve important academic terminology.
5. If the answer is not available in the context,
   say:
   "The information is not specified in the uploaded documents."
6. If possible, mention the relevant page number.

Document Context:
{context}

Question:
{question}

Answer:
""")


# ==========================================
# 6. PDF UPLOAD FUNCTION
# ==========================================

def upload_pdf(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    source_id = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    reader = PdfReader(BytesIO(pdf_bytes))

    documents = []

    # Extract text from every PDF page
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

        raise ValueError(
            "No readable text found in this PDF. "
            "The PDF may be scanned or image-based."
        )

    # ======================================
    # 7. SPLIT DOCUMENT INTO SMALLER CHUNKS
    # ======================================

    chunks = text_splitter.split_documents(
        documents
    )

    if not chunks:

        raise ValueError(
            "No document chunks could be created."
        )

    # Remove previous copies of the same PDF
    # before adding it again

    vector_store.delete(
        where={
            "source_id": source_id
        }
    )

    # Generate unique IDs for every chunk
    ids = [
        f"{source_id}_{i}"
        for i in range(len(chunks))
    ]

    # ======================================
    # 8. STORE EMBEDDINGS IN BATCHES
    # ======================================

    batch_size = 32

    for start in range(0, len(chunks), batch_size):

        end = start + batch_size

        vector_store.add_documents(
            documents=chunks[start:end],
            ids=ids[start:end]
        )

    return source_id


# ==========================================
# 9. QUESTION ANSWERING FUNCTION
# ==========================================

def ask_question(question, source_id=None):

    question = question.strip()

    if not question:

        return "Please enter a question."

    # Prepare source filter
    search_filter = None

    if source_id:

        if isinstance(source_id, list):

            search_filter = {
                "source_id": {
                    "$in": source_id
                }
            }

        else:

            search_filter = {
                "source_id": source_id
            }

    # ======================================
    # 10. IMPROVED RETRIEVAL
    # ======================================

    search_queries = [question]

    # Add targeted searches for duration questions
    question_lower = question.lower()

    if any(
        word in question_lower
        for word in ["duration", "how long", "years"]
    ):

        search_queries.extend([
            "DURATION programme length number of years",
            "Bachelor of Science Honours Computer Science academic duration",
            "programme duration years semesters"
        ])

    retrieved_documents = []
    seen_content = set()

    for search_query in search_queries:

        results = vector_store.similarity_search(
            search_query,
            k=4,
            filter=search_filter
        )

        for doc in results:

            content_key = (
                doc.page_content,
                doc.metadata.get("source_id"),
                doc.metadata.get("page")
            )

            if content_key not in seen_content:

                seen_content.add(content_key)

                retrieved_documents.append(doc)

    # ======================================
    # 11. DISPLAY RETRIEVED DOCUMENTS
    # ======================================

    print("\n========== RETRIEVED DOCUMENTS ==========")

    for i, doc in enumerate(retrieved_documents):

        print(f"\n--- Document {i + 1} ---")

        print(
            "Source:",
            doc.metadata.get("source_name", "Unknown")
        )

        print(
            "Page:",
            doc.metadata.get("page", "Unknown")
        )

        print(doc.page_content)

    print("\n========== END OF RETRIEVAL ==========\n")

    # Check retrieval results
    if not retrieved_documents:

        return (
            "No relevant information found "
            "in the uploaded documents."
        )

    # ======================================
    # 12. PREPARE CONTEXT
    # ======================================

    context_parts = []

    for doc in retrieved_documents:

        page = doc.metadata.get("page", "Unknown")

        context_parts.append(
            f"Page {page}:\n{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    # ======================================
    # 13. GENERATE ANSWER
    # ======================================

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response.content
