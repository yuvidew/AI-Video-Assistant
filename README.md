# AI Video Assistant

AI Video Assistant is a Python and Streamlit application that turns YouTube videos or local audio/video files into structured transcript intelligence. It transcribes the source, generates a summary, extracts action items, key decisions, and open questions, then lets you chat with the transcript using a RAG pipeline.

## Features

- Process YouTube URLs or uploaded audio/video files
- Transcribe audio with Sarvam AI
- Generate a short title and professional summary
- Extract action items with owners and deadlines when available
- Extract key decisions and unresolved questions
- Build a Chroma vector database from the transcript
- Ask transcript-aware questions with a LangChain RAG chain
- Download a Markdown report from the Streamlit UI
- Supports English and Hinglish workflow options

## Tech Stack

- Python 3.11
- Streamlit
- LangChain
- Mistral AI
- Sarvam AI
- ChromaDB
- Hugging Face sentence transformers
- yt-dlp
- pydub and FFmpeg

## Project Structure

```text
.
├── core/
│   ├── extractor.py       # Action items, decisions, and questions
│   ├── rag_engine.py      # RAG question-answering chain
│   ├── summarizer.py      # Title and summary generation
│   ├── transcriber.py     # Sarvam transcription
│   └── vector_store.py    # Chroma vector store setup
├── ui/
│   └── app.py             # Streamlit web interface
├── utils/
│   └── audio_processor.py # YouTube download, conversion, and chunking
├── main.py                # CLI entry point
├── requirements.txt
└── README.md
```

## Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/yuvidew/AI-Video-Assistant.git
cd AI-Video-Assistant
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
SARVAM_API_KEY=your_sarvam_api_key
MISTRAL_API_KEY=your_mistral_api_key
MISTRAL_AI_MODEL=your_mistral_model
MISTRAL_AI_TEMPERATURE=0.7
```

## Run The Streamlit App

```bash
streamlit run ui/app.py
```

In the sidebar, paste a YouTube URL or upload an audio/video file, select the language option, and click **Process source**.

## Run From CLI

```bash
python main.py
```

The CLI will ask for a YouTube URL or local file path, process the media, print the generated report, and start a transcript Q&A loop.

## Output

After processing, the app generates:

- Meeting/video title
- Summary
- Action items
- Key decisions
- Open questions
- Full transcript
- Transcript chat assistant
- Markdown report export

## Notes

- `downloads/`, `vector_db/`, uploaded files, logs, caches, and `.env` are ignored by Git because they are local runtime artifacts.
- Audio and video processing uses a bundled FFmpeg binary through `imageio-ffmpeg`.
- The RAG pipeline stores transcript embeddings locally in ChromaDB during processing.
