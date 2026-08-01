import os
import shutil
import warnings

import imageio_ffmpeg

# Make the bundled ffmpeg binary available before pydub imports AudioSegment.
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
os.environ["PATH"] = os.path.dirname(FFMPEG_EXE) + os.pathsep + os.environ.get("PATH", "")

import yt_dlp

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="Couldn't find ffmpeg or avconv.*",
        category=RuntimeWarning,
    )
    from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# Tell pydub exactly which ffmpeg binary to use for exports/conversions.
AudioSegment.converter = FFMPEG_EXE


def get_yt_dlp_js_runtimes() -> dict:
    """Prefer Node for YouTube JavaScript extraction when it is installed."""
    if shutil.which("node"):
        return {"node": {}}

    return {"deno": {}}


def download_youtube_audio(url: str) -> str:
    """Download a YouTube video's best audio track and convert it to WAV."""
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "ffmpeg_location": FFMPEG_EXE,
        "js_runtimes": get_yt_dlp_js_runtimes(),
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
    return filename


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000) #16khz
    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chuck_minutes: int = 10) -> list:
    """Split a WAV file into fixed-length chunks and return the chunk paths."""
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chuck_minutes * 60 * 1000

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]

        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format = "wav")

        chunks.append(chunk_path)

    return chunks


def process_input(source: str) -> list:
    """Prepare either a YouTube URL or local file as WAV chunks for transcription."""
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")

        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")

        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")

    return chunks

# if __name__ == "__main__":
#     process_input("https://www.youtube.com/watch?v=DLR0SN2sB4Q&t=10s")
