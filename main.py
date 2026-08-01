from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_questions, extract_key_decisions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


def run_pipeline(source: str, language: str = "english") -> dict:
    """Process a video/audio source and return generated meeting intelligence."""
    # Inform the user that the full processing pipeline has started.
    print("Starting AI video assistant")

    # chunks stores smaller audio segments created from the input source.
    chunks = process_input(source)

    # transcript stores the combined text generated from all audio chunks.
    transcript = transcribe_all(chunks, language=language)

    # Show a short transcript preview so the user can confirm transcription started correctly.
    print(f"Raw transcriptions (first 300 characters): {transcript[:300]}")

    # title stores a generated title for the transcript content.
    title = generate_title(transcript)

    # summary stores a concise summary of the transcript.
    summary = summarize(transcript)

    # actions_items stores the action items extracted from the transcript.
    actions_items = extract_action_items(transcript)

    # decisions stores key decisions mentioned in the transcript.
    decisions = extract_key_decisions(transcript)

    # questions stores open questions found in the transcript.
    questions = extract_questions(transcript)

    # rag_chain stores the retrieval chain used for follow-up Q&A.
    rag_chain = build_rag_chain(transcript)

    # Return all generated outputs so the CLI can display and query them.
    return {
        "title": title,
        "summary": summary,
        "action_items": actions_items,
        "key_decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    # CLI entry point that runs only when this file is executed directly.

    # source stores the YouTube URL or local file path entered by the user.
    source = input("Enter YouTube URL or local file path: ").strip()

    # language stores the transcription language, defaulting to English if left blank.
    language = input("Language (english/hinglish): ").strip() or "english"

    # result stores all outputs returned by the processing pipeline.
    result = run_pipeline(source, language)

    # Print the generated title, summary, action items, decisions, and questions.
    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nAction Items:\n{result['action_items']}")
    print(f"\nKey Decisions:\n{result['key_decisions']}")
    print(f"\nOpen Questions:\n{result['questions']}")
    print("=" * 60)

    # Start an interactive Q&A loop over the processed transcript.
    print("\nChat with your meeting (type 'exit' to quit)\n")

    # rag_chain stores the Q&A chain from the pipeline result.
    rag_chain = result["rag_chain"]

    # Keep accepting questions until the user exits.
    while True:
        # question stores the latest user question from the chat loop.
        question = input("You: ").strip()

        # Exit the chat loop when the user enters a quit command.
        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break

        # Skip empty questions instead of sending them to the RAG chain.
        if not question:
            continue

        # answer stores the response generated from the transcript-aware Q&A chain.
        answer = ask_question(rag_chain, question)
        print(f"\nAssistant: {answer}\n")
