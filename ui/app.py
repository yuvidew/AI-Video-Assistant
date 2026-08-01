import os
import re
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.chdir(PROJECT_ROOT)
load_dotenv(PROJECT_ROOT / ".env")

from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import ask_question, build_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import process_input


st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="AV",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_custom_styles() -> None:
    """Apply app-level styling inspired by modern AI dashboard interfaces."""
    st.markdown(
        """
        <style>
        :root {
            --surface: #ffffff;
            --surface-soft: #f7f8fa;
            --ink: #111827;
            --muted: #6b7280;
            --line: #e5e7eb;
            --blue: #2563eb;
            --teal: #0f766e;
            --amber: #d97706;
        }

        .stApp {
            background: var(--surface-soft);
            color: var(--ink);
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid var(--line);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: var(--ink);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        .app-header {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 28px 30px;
            margin-bottom: 22px;
        }

        .eyebrow {
            color: var(--teal);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0;
            text-transform: uppercase;
            margin-bottom: 8px;
        }

        .app-title {
            color: var(--ink);
            font-size: 2.45rem;
            line-height: 1.1;
            font-weight: 800;
            letter-spacing: 0;
            margin: 0;
        }

        .app-subtitle {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.6;
            max-width: 760px;
            margin-top: 12px;
            margin-bottom: 0;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            margin-bottom: 18px;
        }

        .metric-card {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 16px;
            min-height: 96px;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .metric-value {
            color: var(--ink);
            font-size: 1.35rem;
            line-height: 1.2;
            font-weight: 800;
            overflow-wrap: anywhere;
        }

        .soft-panel {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 18px;
        }

        .section-title {
            color: var(--ink);
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 8px;
        }

        .helper-text {
            color: var(--muted);
            font-size: 0.9rem;
            line-height: 1.5;
        }

        div[data-testid="stTabs"] button {
            font-weight: 700;
        }

        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 8px;
            font-weight: 700;
        }

        textarea,
        input {
            border-radius: 8px !important;
        }

        @media (max-width: 900px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }

            .app-title {
                font-size: 2rem;
            }
        }

        @media (max-width: 560px) {
            .metric-grid {
                grid-template-columns: 1fr;
            }

            .app-header {
                padding: 22px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Create all Streamlit session values used by the interface."""
    defaults = {
        "pipeline_result": None,
        "transcript": "",
        "rag_chain": None,
        "source_label": "",
        "chat_history": [],
        "last_error": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_workspace() -> None:
    """Clear processed results and chat history from the current UI session."""
    st.session_state.pipeline_result = None
    st.session_state.transcript = ""
    st.session_state.rag_chain = None
    st.session_state.source_label = ""
    st.session_state.chat_history = []
    st.session_state.last_error = ""


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe filename for uploaded media."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename).strip("._")
    return cleaned or "uploaded_media"


def save_uploaded_file(uploaded_file) -> str:
    """Save a Streamlit uploaded file and return its local path."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = UPLOAD_DIR / sanitize_filename(uploaded_file.name)

    with open(file_path, "wb") as output_file:
        output_file.write(uploaded_file.getbuffer())

    return str(file_path)


def run_pipeline_for_ui(source: str, language: str) -> dict:
    """Run the existing project pipeline while keeping the transcript for the UI."""
    chunks = process_input(source)
    transcript = transcribe_all(chunks, language=language)
    title = generate_title(transcript)
    summary = summarize(transcript)
    action_items = extract_action_items(transcript)
    key_decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": key_decisions,
        "questions": questions,
        "rag_chain": rag_chain,
        "transcript": transcript,
    }


def count_lines(text: str) -> int:
    """Count meaningful non-empty lines in generated text."""
    return len([line for line in text.splitlines() if line.strip()])


def build_markdown_report(result: dict, transcript: str) -> str:
    """Build a downloadable Markdown report from the processed result."""
    return f"""# {result.get("title", "AI Video Assistant Report")}

## Summary
{result.get("summary", "")}

## Action Items
{result.get("action_items", "")}

## Key Decisions
{result.get("key_decisions", "")}

## Open Questions
{result.get("questions", "")}

## Transcript
{transcript}
"""


def render_header() -> None:
    """Render the main app header."""
    st.markdown(
        """
        <div class="app-header">
            <div class="eyebrow">Transcript intelligence workspace</div>
            <h1 class="app-title">AI Video Assistant</h1>
            <p class="app-subtitle">
                Turn a YouTube video or local audio file into a structured summary,
                action items, key decisions, open questions, and a searchable chat assistant.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, str, str, bool]:
    """Render source controls and return the selected source, language, and submit state."""
    with st.sidebar:
        st.title("Workspace")
        st.caption("Choose a source, process it, then chat with the transcript.")

        source_mode = st.radio(
            "Source type",
            options=["YouTube URL", "Upload file"],
            horizontal=False,
        )

        source = ""
        source_label = ""

        if source_mode == "YouTube URL":
            source = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
            ).strip()
            source_label = source
        else:
            uploaded_file = st.file_uploader(
                "Audio or video file",
                type=["wav", "mp3", "m4a", "mp4", "webm", "mov", "avi", "mkv"],
            )
            if uploaded_file is not None:
                source = save_uploaded_file(uploaded_file)
                source_label = uploaded_file.name

        language_label = st.selectbox("Language", options=["English", "Hinglish"])
        language = language_label.lower()

        process_clicked = st.button(
            "Process source",
            type="primary",
            use_container_width=True,
        )

        st.button(
            "Clear workspace",
            use_container_width=True,
            on_click=reset_workspace,
        )

        st.divider()
        st.caption("The UI stores results only in this Streamlit session.")

    return source, source_label, language, process_clicked


def render_empty_state() -> None:
    """Render the initial state before a source has been processed."""
    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown(
            """
            <div class="soft-panel">
                <div class="section-title">Start with a video or audio source</div>
                <div class="helper-text">
                    Add a YouTube URL or upload a local file from the sidebar. After processing,
                    this workspace will show the generated meeting report and activate transcript chat.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="soft-panel">
                <div class="section-title">Output structure</div>
                <div class="helper-text">
                    Summary, action items, decisions, open questions, transcript preview,
                    Markdown export, and a RAG-based chat assistant.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_metrics(result: dict, transcript: str) -> None:
    """Render compact metrics for the processed transcript."""
    word_count = len(transcript.split())
    action_count = count_lines(result.get("action_items", ""))
    decision_count = count_lines(result.get("key_decisions", ""))
    question_count = count_lines(result.get("questions", ""))

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Transcript words</div>
                <div class="metric-value">{word_count:,}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Action lines</div>
                <div class="metric-value">{action_count}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Decision lines</div>
                <div class="metric-value">{decision_count}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Question lines</div>
                <div class="metric-value">{question_count}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_results() -> None:
    """Render processed title, tabs, and report download."""
    result = st.session_state.pipeline_result
    transcript = st.session_state.transcript

    if not result:
        render_empty_state()
        return

    st.subheader(result.get("title") or "Processed Video")
    st.caption(f"Source: {st.session_state.source_label}")
    render_metrics(result, transcript)

    summary_tab, actions_tab, decisions_tab, questions_tab, transcript_tab = st.tabs(
        ["Summary", "Action Items", "Key Decisions", "Open Questions", "Transcript"]
    )

    with summary_tab:
        st.markdown(result.get("summary") or "No summary generated.")

    with actions_tab:
        st.markdown(result.get("action_items") or "No action items generated.")

    with decisions_tab:
        st.markdown(result.get("key_decisions") or "No key decisions generated.")

    with questions_tab:
        st.markdown(result.get("questions") or "No open questions generated.")

    with transcript_tab:
        st.text_area("Full transcript", value=transcript, height=360)

    st.download_button(
        "Download Markdown report",
        data=build_markdown_report(result, transcript),
        file_name="ai_video_assistant_report.md",
        mime="text/markdown",
    )


def render_chat() -> None:
    """Render the transcript chat assistant."""
    st.divider()
    st.subheader("Chat with the transcript")

    if st.session_state.rag_chain is None:
        st.info("Process a source first to activate transcript chat.")
        return

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about this video or meeting")

    if not prompt:
        return

    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the transcript..."):
            answer = ask_question(st.session_state.rag_chain, prompt)
        st.markdown(answer)

    st.session_state.chat_history.append({"role": "assistant", "content": answer})


def main() -> None:
    """Run the Streamlit application."""
    apply_custom_styles()
    init_session_state()
    render_header()

    source, source_label, language, process_clicked = render_sidebar()

    if process_clicked:
        if not source:
            st.warning("Add a YouTube URL or upload a file before processing.")
        else:
            try:
                with st.status("Processing source", expanded=True) as status:
                    st.write("Preparing audio and creating chunks...")
                    st.write("Transcribing, summarizing, extracting insights, and building chat...")
                    result = run_pipeline_for_ui(source, language)
                    status.update(label="Processing complete", state="complete", expanded=False)

                st.session_state.pipeline_result = result
                st.session_state.transcript = result["transcript"]
                st.session_state.rag_chain = result["rag_chain"]
                st.session_state.source_label = source_label or source
                st.session_state.chat_history = []
                st.session_state.last_error = ""
                st.rerun()
            except Exception as exc:
                st.session_state.last_error = str(exc)
                st.error(f"Processing failed: {exc}")

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    render_results()
    render_chat()


if __name__ == "__main__":
    main()
