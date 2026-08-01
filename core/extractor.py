#Actionable items, decision, questions

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

import os
from dotenv import load_dotenv

load_dotenv()

MISTRAL_MODEL = os.getenv("MISTRAL_AI_MODEL")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_AI_TEMPERATURE = float(os.getenv("MISTRAL_AI_TEMPERATURE", "0.7"))


# Creates the configured Mistral LLM object used by the extractor chains.
def get_llm():
    """
    Build the ChatMistralAI client from environment configuration.

    Returns:
        ChatMistralAI: A LangChain-compatible chat model for transcript extraction tasks.
    """
    # Use the model name, API key, and temperature values loaded from the .env file.
    return ChatMistralAI(
        model=MISTRAL_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=MISTRAL_AI_TEMPERATURE
    )


# Builds a reusable LangChain pipeline for extracting specific information from transcripts.
def build_chain(system_prompt : str) :
    """
    Create a LangChain chain using the supplied system prompt.

    The returned chain accepts transcript text, wraps it into the prompt input format,
    sends it to the LLM, and parses the response as a plain string.

    Args:
        system_prompt (str): Instructions that tell the LLM what to extract.

    Returns:
        Runnable: A reusable extraction chain for transcript text.
    """
    # Initialize the LLM that will process the extraction prompt.
    llm = get_llm()

    # Build a chat prompt with extraction instructions and the transcript placeholder.
    chain_prompt = ChatPromptTemplate.from_messages([
        (
            "system", system_prompt
        ),
        (
            "human", "{text}"
        )
    ])

    # Convert raw transcript text into {"text": transcript}, run the prompt, then parse output.
    return (
        RunnablePassthrough() 
        | RunnableLambda(lambda x : { "text" : x}) 
        | chain_prompt
        | llm
        | StrOutputParser()
    )


# Extracts task assignments and follow-up work from the meeting transcript.
def extract_action_items(transcript: str) -> str:
    """
    Extract action items from a meeting transcript.

    Args:
        transcript (str): The full meeting transcript text.

    Returns:
        str: A numbered list of action items with task, owner, and deadline details.
    """
    # Create a chain with instructions focused on tasks, owners, and deadlines.
    chain = build_chain(
         "You are an expert meeting analyst. From the meeting transcript, "
        "extract all action items. For each provide:\n"
        "- Task description\n"
        "- Owner (who is responsible)\n"
        "- Deadline (if mentioned, else write 'Not specified')\n\n"
        "Format as a numbered list. If none found say 'No action items found.'"
    )

    # Run the chain against the transcript and return the extracted action items.
    return chain.invoke(transcript)


# Extracts important decisions that were made during the meeting.
def extract_key_decisions(transcript: str) -> str:
    """
    Extract key decisions from a meeting transcript.

    Args:
        transcript (str): The full meeting transcript text.

    Returns:
        str: A numbered list of decisions made during the meeting.
    """
    # Create a chain with instructions focused only on decisions.
    chain = build_chain(
        "You are an expert meeting analyst. From the meeting transcript, "
        "extract all key decisions made. Format as a numbered list. "
        "If none found say 'No key decisions found.'"
    )

    # Run the chain against the transcript and return the extracted decisions.
    return chain.invoke(transcript)


# Extracts unresolved questions or follow-up topics from the meeting transcript.
def extract_questions(transcript: str) -> str:
    """
    Extract open questions and follow-up topics from a meeting transcript.

    Args:
        transcript (str): The full meeting transcript text.

    Returns:
        str: A numbered list of unresolved questions or topics needing follow-up.
    """
    # Create a chain with instructions focused on open questions and follow-up topics.
    chain = build_chain(
        "From the meeting transcript, extract all unresolved questions "
        "or topics needing follow-up. Format as a numbered list. "
        "If none found say 'No open questions found.'"
    )

    # Run the chain against the transcript and return the extracted questions.
    return chain.invoke(transcript)
