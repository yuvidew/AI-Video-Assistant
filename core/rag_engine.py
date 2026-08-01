import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever

from dotenv import load_dotenv

load_dotenv()

MISTRAL_MODEL = os.getenv("MISTRAL_AI_MODEL")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_AI_TEMPERATURE = float(os.getenv("MISTRAL_AI_TEMPERATURE", "0.7"))


def get_llm():
    """
    Create the Mistral chat model used by the RAG question-answering chain.

    The model name, API key, and temperature are loaded from the .env file so
    the rest of the code can reuse one consistent LLM configuration.
    """
    return ChatMistralAI(
        model=MISTRAL_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=MISTRAL_AI_TEMPERATURE
    )


def format_docs(docs):
    """
    Convert retrieved Chroma documents into one context string for the prompt.

    The retriever returns a list of Document objects. The LLM prompt needs plain
    text, so this function joins only the page_content from each document.
    """
    return "\n\n".join([doc.page_content for doc in docs])


def build_rag_chain(transcript: str):
    """
    Build a complete RAG chain from a new transcript.

    This function creates a fresh vector store from the transcript, creates a
    retriever to search that vector store, and connects the retriever, prompt,
    LLM, and output parser into one LangChain pipeline.
    """

    # Build and persist a vector database from the transcript text.
    vector_store = build_vector_store(transcript)

    # Create a retriever that will return the 4 most relevant transcript chunks.
    retriever = get_retriever(vector_store=vector_store, k=4)

    # Load the LLM that will answer questions using retrieved transcript context.
    llm = get_llm()

    # Prompt tells the model to answer only from retrieved transcript context.
    prompt = ChatPromptTemplate.from_messages(

        [
            (
                "system",
                """You are an expert meeting assistant. Answer the user's question 
                based ONLY on the meeting transcript context provided below.

                If the answer is not found in the context, say: 
                "I could not find this information in the meeting transcript."

                Always be concise and precise. If quoting someone, mention it clearly.

                Context from meeting transcript:
                {context}""",
            ),
            ("human", "{question}"),
        ]
    )

    # Full LCEL RAG pipeline:
    # 1. The retriever searches relevant transcript chunks for the user question.
    # 2. format_docs converts retrieved Documents into plain text context.
    # 3. RunnablePassthrough forwards the original user question to the prompt.
    # 4. The prompt, LLM, and parser produce the final plain-text answer.
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question" : RunnablePassthrough(),
        }
        | prompt 
        | llm
        | StrOutputParser() 
    )

    return rag_chain


def load_rag_chain():
    """
    Load a RAG chain from an existing vector store on disk.

    Use this when the transcript has already been indexed earlier. Instead of
    rebuilding embeddings, it loads the saved Chroma collection and creates a
    question-answering chain around it.
    """
    # Load the already-created Chroma database from the vector_db directory.
    vector_store = load_vector_store()

    # Create the retriever from the loaded vector store.
    retriever = get_retriever(vector_store=vector_store, k=4)

    # Load the LLM used to generate answers from retrieved context.
    llm = get_llm()

    # Same prompt style as build_rag_chain: only answer from transcript context.
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant. Answer the user's question 
            based ONLY on the meeting transcript context provided below.

            If the answer is not found in the context, say: 
            "I could not find this information in the meeting transcript."

            Always be concise and precise. If quoting someone, mention it clearly.

            Context from meeting transcript:
            {context}""",
        ),
        ("human", "{question}"),
    ])


    # Build the same LCEL RAG pipeline, but using the loaded vector store.
    rag_chain = (
        {
            "context":  retriever| RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def ask_question(rag_chain, question:str) -> str:
    """
    Ask a question using an already-built RAG chain.

    The chain handles retrieval, context formatting, prompt creation, model
    invocation, and output parsing. This helper only logs the question and
    answer, then returns the answer string.
    """
    # Print the question so it is visible in the terminal while testing.
    print(f"Question : {question}")

    # Invoke the RAG chain with the user's question.
    answer = rag_chain.invoke(question)

    # Print and return the final answer generated by the chain.
    print(f"answer :{answer}")
    return answer
