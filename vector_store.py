import os
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

vectordb = None


def init_vector_store(persist_dir="./chroma_db"):
    global vectordb
    embeddings = HuggingFaceEmbeddings(
        model_name="C:/Users/Administrator/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        model_kwargs={"device": "cpu"}
    )

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    else:
        vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vectordb


def add_document(file_path: str, file_type: str):
    global vectordb
    if vectordb is None:
        init_vector_store()

    if file_type == "pdf":
        reader = PdfReader(file_path)
        text = "\n".join([page.extract_text() for page in reader.pages])
    elif file_type == "txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        raise ValueError("不支持的文件类型")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    chunks = splitter.split_text(text)

    ids = [f"{os.path.basename(file_path)}_{i}" for i in range(len(chunks))]

    vectordb.add_texts(chunks, ids=ids)
    # vectordb.persist()
    return len(chunks)


def search_relevant_chunks(query: str, k: int = 3):
    if vectordb is None:
        return []
    docs = vectordb.similarity_search(query, k=k)
    return [doc.page_content for doc in docs]