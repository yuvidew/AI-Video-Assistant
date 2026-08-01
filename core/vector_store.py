import os
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"


def get_embeddings():
    """
    Create the embedding model used to convert transcript text into vectors.

    The vector store cannot search raw text directly. It first turns each text
    chunk into a numeric embedding, then compares those embeddings during search.
    """
    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )

def build_vector_store(transcript: str) -> Chroma:
    """
    Build and save a Chroma vector store from a meeting transcript.

    This function splits the full transcript into smaller chunks, wraps each
    chunk in a LangChain Document, creates embeddings for those chunks, and
    stores everything in Chroma so it can be searched later by the RAG engine.
    """
    print("Building vector store")

    # Split the transcript into small overlapping pieces so retrieval can find
    # the most relevant parts instead of searching one huge text block.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )

    # Convert the transcript string into a list of smaller text chunks.
    chunks = splitter.split_text(transcript)

    # Wrap every text chunk as a Document and store its position in metadata.
    # The metadata helps identify which chunk was retrieved later.
    docs = [
        Document(page_content=chunk , metadata = {"chunk_index" : i})
        for i, chunk in enumerate(chunks)
    ]

    # Load the same embedding model that will also be used when querying Chroma.
    embeddings = get_embeddings()

    # Create the Chroma database from the transcript documents and persist it
    # under CHROMA_DIR so it can be loaded again without rebuilding.
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    return vector_store

def load_vector_store() -> Chroma:
    """
    Load an existing Chroma vector store from disk.

    Use this when the transcript has already been indexed before. It connects to
    the saved Chroma collection using the same embedding function used at build
    time, which allows future questions to search the stored transcript chunks.
    """
    # Chroma needs the embedding function so it can embed user questions before
    # comparing them with the stored transcript chunks.
    embeddings = get_embeddings()

    # Reconnect to the persisted Chroma collection stored in CHROMA_DIR.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store


def get_retriever(vector_store : Chroma, k :int = 4):
    """
    Create a retriever from the Chroma vector store.

    A retriever is the search interface used by the RAG chain. For each user
    question, it returns the top `k` transcript chunks that are most similar to
    the question.
    """
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )
