import os
import tempfile
import streamlit as st
from rag import create_retriever, create_rag_chain

st.set_page_config(page_title="Groq RAG Chatbot")
st.title("Document Q&A Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = []

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or text files", type=["pdf", "txt"], accept_multiple_files=True
)

if uploaded_files:
    names = [f.name for f in uploaded_files]
    if names != st.session_state.loaded_files:
        with st.spinner("Processing documents..."):
            try:
                paths = []
                for f in uploaded_files:
                    suffix = os.path.splitext(f.name)[1]
                    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                    temp.write(f.read())
                    temp.close()
                    paths.append(temp.name)
                retriever = create_retriever(paths)
                st.session_state.chain = create_rag_chain(retriever)
                st.session_state.loaded_files = names
                st.session_state.messages = []
                st.sidebar.success("Documents are ready")
            except Exception as e:
                st.session_state.chain = None
                st.sidebar.error(f"Could not process documents: {e}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask a question about your documents")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        if st.session_state.chain is None:
            answer = "Please upload a document first."
        else:
            try:
                with st.spinner("Thinking..."):
                    answer = st.session_state.chain.invoke(question)
            except Exception as e:
                answer = f"Something went wrong: {e}"
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
