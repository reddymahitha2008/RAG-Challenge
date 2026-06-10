import os
from pathlib import Path
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


st.set_page_config(
    page_title="Zyro Dynamics HR Help Desk",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Zyro Dynamics HR Help Desk")
st.write("Ask questions about Zyro Dynamics HR policies.")


# Load API keys from Streamlit secrets
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

if "LANGCHAIN_API_KEY" in st.secrets:
    os.environ["LANGCHAIN_API_KEY"] = st.secrets["LANGCHAIN_API_KEY"]
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "zyro-rag-challenge"


REFUSAL_MESSAGE = (
    "I can only answer questions related to Zyro Dynamics HR policy documents. "
    "This question is outside the available HR policy information."
)

HR_KEYWORDS = [
    "zyro", "hr", "employee", "policy", "handbook", "company",
    "leave", "earned leave", "sick leave", "maternity", "paternity",
    "work from home", "wfh", "remote", "hybrid",
    "salary", "ctc", "compensation", "benefits", "payroll",
    "conduct", "ethics", "discipline",
    "performance", "review", "appraisal", "apr", "pip", "rating",
    "posh", "harassment", "icc", "complaint",
    "onboarding", "joining", "probation",
    "separation", "resignation", "notice period", "full and final", "fnf",
    "travel", "expense", "reimbursement", "claim",
    "it", "data", "security", "device", "laptop", "password"
]


def is_hr_question(question):
    q = question.lower()
    return any(keyword in q for keyword in HR_KEYWORDS)


@st.cache_resource
def build_rag_pipeline():
    pdf_files = list(Path(".").rglob("*.pdf"))

    if len(pdf_files) == 0:
        st.error("No PDF files found. Please upload the HR policy PDFs with app.py.")
        st.stop()

    documents = []

    for pdf in pdf_files:
        loader = PyPDFLoader(str(pdf))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = pdf.name

        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 20,
            "lambda_mult": 0.5
        }
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.1,
        max_tokens=512
    )

    prompt = ChatPromptTemplate.from_template("""
You are Zyro Dynamics HR Help Desk Assistant.

Answer the employee question using ONLY the provided Zyro Dynamics HR policy context.

Rules:
1. Use only the given context.
2. Do not use outside knowledge.
3. Give a direct, clear, employee-friendly answer.
4. Include exact policy details such as days, limits, timelines, eligibility, approval rules, or process steps when available.
5. Mention the relevant policy/document name if available.
6. If the answer is not found in the context, say:
   "I could not find this information in the Zyro Dynamics HR policy documents."
7. Do not guess.

Context:
{context}

Employee Question:
{question}

Answer:
""")

    def format_docs(docs):
        formatted_docs = []

        for doc in docs:
            source = doc.metadata.get("source", "Unknown Policy Document")
            page = doc.metadata.get("page", "Unknown")
            content = doc.page_content

            formatted_docs.append(
                f"Source: {source}, Page: {page}\n{content}"
            )

        return "\n\n".join(formatted_docs)

    return retriever, llm, prompt, format_docs


retriever, llm, prompt, format_docs = build_rag_pipeline()


def ask_bot(question):
    if not is_hr_question(question):
        return REFUSAL_MESSAGE, []

    docs = retriever.invoke(question)

    if not docs:
        return "I could not find this information in the Zyro Dynamics HR policy documents.", []

    context = format_docs(docs)

    messages = prompt.format_messages(
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown Policy Document")
        page = doc.metadata.get("page", "Unknown")
        sources.append(f"{source}, page {page}")

    sources = list(dict.fromkeys(sources))

    return response.content, sources


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_question = st.chat_input("Ask an HR policy question...")

if user_question:
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )

    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Searching Zyro HR policy documents..."):
            answer, sources = ask_bot(user_question)

        st.write(answer)

        if sources:
            with st.expander("Source citations"):
                for source in sources:
                    st.write(source)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )