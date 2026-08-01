import os
import warnings

import imageio_ffmpeg
import requests
from dotenv import load_dotenv

# Make the bundled ffmpeg binary available before pydub imports AudioSegment.
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
os.environ["PATH"] = os.path.dirname(FFMPEG_EXE) + os.pathsep + os.environ.get("PATH", "")

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="Couldn't find ffmpeg or avconv.*",
        category=RuntimeWarning,
    )
    from pydub import AudioSegment

# Load .env here so this module works even when the caller forgets to load it first.
load_dotenv()

# Tell pydub exactly which ffmpeg binary to use for exports/conversions.
AudioSegment.converter = FFMPEG_EXE

# Sarvam's sync STT-translate API rejects audio longer than 30 seconds.
# We slice each chunk into 25-second pieces to keep a small safety margin.
SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")


def get_sarvam_api_key() -> str:
    """Read the Sarvam API key and show a clear setup error if it is missing."""
    api_key = os.getenv("SARVAM_API_KEY")

    if not api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is not set. Add SARVAM_API_KEY=your_key to .env "
            "or set it in your shell before running the app."
        )

    return api_key


def _send_to_sarvam(piece_path: str) -> str:
    """Send one <=30-second WAV file to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": get_sarvam_api_key()}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\nSarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Transcribe one chunk with Sarvam.

    Sarvam sync API only accepts short audio files, so this function splits the
    chunk into 25-second pieces, sends each piece, and joins the transcripts.
    """
    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start : start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  -> Sarvam piece {i + 1}/{total_pieces} ...")
            full_text += _send_to_sarvam(piece_path) + " "
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return full_text.strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Transcribe one audio chunk with Sarvam for every language option.

    The language argument is kept so existing callers can still pass "english"
    or "hinglish", but both routes now use Sarvam only.
    """
    return transcribe_chunk_sarvam(chunk_path)


def transcribe_all(chunks: list, language: str = "english") -> str:
    """Transcribe all audio chunks with Sarvam and combine them into one transcript."""
    selected_language = (language or "english").strip().lower()
    full_transcript = ""

    print(f"Using Sarvam AI for {selected_language} transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "

    print("Transcription complete.")

    return full_transcript.strip()
