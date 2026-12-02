
import streamlit as st
from rag_pipeline import ask_question, upload_pdf

st.set_page_config(page_title="University PDF Chatbot")

st.title("University PDF Chatbot")

st.write("Upload multiple PDFs and ask questions from them.")

# Multiple PDF Upload
uploaded_files = st.file_uploader(
    "Upload your PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

# Process uploaded PDFs
if uploaded_files:

    st.write("### Selected PDF Files")

    for file in uploaded_files:
        st.write(f"📄 {file.name}")

    if st.button("Process PDFs"):

        source_ids = []

        with st.spinner("Processing PDF files..."):

            try:
                for file in uploaded_files:

                    source_id = upload_pdf(file)
                    source_ids.append(source_id)

                st.session_state["source_ids"] = source_ids

                st.success(
                    f"Successfully processed {len(source_ids)} PDF files!"
                )

            except Exception as e:
                st.error(f"Error processing PDF: {e}")


# Question Answering
if "source_ids" in st.session_state:

    question = st.text_input("Enter your question:")

    if st.button("Ask"):

        if question:

            with st.spinner("Finding the answer..."):

                answer = ask_question(
                    question,
                    st.session_state["source_ids"]
                )

            st.write("### Answer:")
            st.write(answer)

        else:
            st.warning("Please enter a question.")
