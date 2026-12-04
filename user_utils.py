import glob
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import joblib
import pandas as pd
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FAISS_DIR = "faiss_policy_index"
MODEL_PATH = "modelsvm_fastembed.joblib"


def get_embeddings() -> FastEmbedEmbeddings:
    """Return local FastEmbed embedding model."""
    return FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def read_pdf_data(pdf_source) -> str:
    """Extract text from a PDF file path or Streamlit UploadedFile."""
    reader = PdfReader(pdf_source)
    return "\n".join((page.extract_text() or "").strip() for page in reader.pages if page.extract_text())


def split_text_to_docs(text: str, source_name: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> list[Document]:
    """Split extracted policy text into Document chunks with source metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        Document(page_content=chunk, metadata={"source": source_name})
        for chunk in splitter.split_text(text)
        if chunk.strip()
    ]


def build_or_load_policy_index(embeddings: FastEmbedEmbeddings) -> FAISS:
    """Load local FAISS policy index, or build it automatically from Documents/*.pdf."""
    if os.path.isdir(FAISS_DIR) and os.path.exists(os.path.join(FAISS_DIR, "index.faiss")):
        return FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)

    pdf_paths = sorted(glob.glob("Documents/*.pdf"))
    all_docs: list[Document] = []
    for path in pdf_paths:
        text = read_pdf_data(path)
        all_docs.extend(split_text_to_docs(text, os.path.basename(path)))

    if not all_docs:
        raise FileNotFoundError("No policy PDFs found in Documents/ and no saved FAISS index exists.")

    vs = FAISS.from_documents(all_docs, embeddings)
    vs.save_local(FAISS_DIR)
    return vs


def add_pdf_to_policy_index(pdf_file, embeddings: FastEmbedEmbeddings) -> int:
    """Extract an uploaded PDF and add its chunks into the local FAISS policy store."""
    name = getattr(pdf_file, "name", "Uploaded_Policy.pdf")
    text = read_pdf_data(pdf_file)
    new_docs = split_text_to_docs(text, name)
    if os.path.isdir(FAISS_DIR) and os.path.exists(os.path.join(FAISS_DIR, "index.faiss")):
        vs = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)
        vs.add_documents(new_docs)
    else:
        vs = FAISS.from_documents(new_docs, embeddings)
    vs.save_local(FAISS_DIR)
    return len(new_docs)


def build_llm(provider: str, model_name: str, temperature: float, base_url: str, api_key: str = ""):
    """Instantiate the selected LangChain chat model."""
    if provider == "Ollama (Local / Remote)":
        return ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key, base_url=base_url or None)


def get_policy_answer(vector_store: FAISS, query: str, llm, k: int = 3) -> tuple[str, list[Document]]:
    """Retrieve matching policy chunks from FAISS and generate a grounded answer."""
    docs = vector_store.similarity_search(query, k=k)
    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'Policy')}]\n{d.page_content}" for d in docs
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful internal company support assistant. Answer the employee's "
                "question using ONLY the company policy excerpts below.\n\nPolicy Context:\n{context}",
            ),
            ("human", "{question}"),
        ]
    )
    answer = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": query}).strip()
    return answer, docs


def train_svm_from_csv(csv_source, embeddings: FastEmbedEmbeddings):
    """Embed ticket texts from CSV and train a balanced SVM classifier."""
    df = pd.read_csv(csv_source, header=None, names=["text", "label"])
    df = df.dropna(subset=["text", "label"])
    vectors = embeddings.embed_documents(df["text"].astype(str).tolist())
    labels = df["label"].astype(str).tolist()
    x_train, x_test, y_train, y_test = train_test_split(
        vectors, labels, test_size=0.25, random_state=42, stratify=labels
    )
    clf = make_pipeline(StandardScaler(), SVC(class_weight="balanced"))
    clf.fit(x_train, y_train)
    acc = float(clf.score(x_test, y_test))
    return clf, acc, len(df)


def load_or_train_classifier(embeddings: FastEmbedEmbeddings):
    """Load saved FastEmbed SVM classifier or train one from Tickets.csv."""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    clf, _, _ = train_svm_from_csv("Tickets.csv", embeddings)
    joblib.dump(clf, MODEL_PATH)
    return clf


def predict_department(text: str, embeddings: FastEmbedEmbeddings) -> str:
    """Embed a ticket text and predict its target department (HR, IT, Transportation)."""
    clf = load_or_train_classifier(embeddings)
    vec = embeddings.embed_query(text)
    return str(clf.predict([vec])[0])
