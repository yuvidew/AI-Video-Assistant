from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

import os
from dotenv import load_dotenv

load_dotenv()

MISTRAL_MODEL = os.getenv("MISTRAL_AI_MODEL")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_AI_TEMPERATURE = float(os.getenv("MISTRAL_AI_TEMPERATURE", "0.7"))


# Creates the configured Mistral LLM object used by all summarization-related chains.
def get_llm():
    """
    Build the ChatMistralAI client from environment configuration.

    Returns:
        ChatMistralAI: A LangChain-compatible chat model for summary and title generation.
    """
    # Read the model name, API key, and temperature from the module-level environment values.
    return ChatMistralAI(
        model=MISTRAL_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=MISTRAL_AI_TEMPERATURE
    )


# Breaks a large transcript into smaller text chunks before sending it to the LLM.
def split_transcript(transcript: str) -> list:
    """
    Split a long transcript into overlapping chunks that fit better in the LLM context.

    Args:
        transcript (str): The full meeting transcript text.

    Returns:
        list: Smaller transcript chunks ready for individual summarization.
    """

    # Configure the splitter with a max chunk size and overlap between neighboring chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    # Return the transcript as a list of chunk strings.
    return splitter.split_text(transcript)


# Generates the final meeting summary from the full transcript.
def summarize(transcript: str) -> str:
    """
    Summarize a full meeting transcript using a two-step map/combine process.

    The transcript is first split into chunks. Each chunk is summarized separately,
    then those partial summaries are combined into one final professional summary.

    Args:
        transcript (str): The full meeting transcript text.

    Returns:
        str: The final meeting summary.
    """
    # Initialize the LLM once and reuse it for both the chunk and final summary chains.
    llm = get_llm()

    # Build the prompt used to summarize each individual transcript chunk.
    map_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize this portion of a meeting transcript concisely."),
            ("human", "{text}")
        ]
    )

    # Connect the chunk prompt, LLM, and string parser into one reusable chain.
    map_chain = map_prompt | llm | StrOutputParser()

    # Split the full transcript into smaller chunks to avoid sending too much text at once.
    chunks = split_transcript(transcript=transcript)

    # Run the map chain on every chunk to create smaller partial summaries.
    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]

    # Combine all chunk summaries into one text block for the final summarization step.
    combined = "\n\n".join(chunk_summaries)

    # Build the prompt used to merge the partial summaries into the final output.
    combined_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert meeting summarizer. Combine these partial summaries "
                "into one final professional meeting summary in bullet points.",
            ),
            (
                "human", "{text}"
            ),
        ]
    )

    # Create the final chain that accepts combined text and returns a parsed string response.
    combined_chain = (
        # Convert the plain combined text into the input shape expected by the prompt.
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | combined_prompt
        | llm
        | StrOutputParser()
    )

    return combined_chain.invoke(combined)


# Generates a short title for the meeting based on the transcript.
def generate_title(transcript: str) -> str:
    """
    Generate a short professional meeting title from the transcript.

    Only the first part of the transcript is used so title generation stays fast
    and does not send unnecessary text to the model.

    Args:
        transcript (str): The full meeting transcript text.

    Returns:
        str: A short meeting title.
    """

    # Initialize a fresh LLM client for title generation.
    llm = get_llm()

    # Ask the model to return only the title, without explanation or extra formatting.
    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the meeting transcript, generate a short professional meeting title "
            "(max 8 words). Only return the title, nothing else.",
        ),
        (
            "human", "{text}"
        ),
    ])

    # Build a chain that wraps the transcript text, prompts the model, and parses the text output.
    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | title_prompt
        | llm
        | StrOutputParser()
    )

    # Use only the first 2000 characters to keep the title prompt compact.
    return title_chain.invoke(transcript[:2000])
