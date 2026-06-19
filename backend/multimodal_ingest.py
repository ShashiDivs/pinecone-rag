import base64
import mimetypes
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from langchain_core.documents import Document
from openai import OpenAI

from config import CHAT_MODEL, TRANSCRIPTION_MODEL, VIDEO_FRAME_INTERVAL, VIDEO_MAX_FRAMES


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SUPPORTED_EXTENSIONS = {".pdf"} | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def detect_modality(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".pdf":
        return "pdf"
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in AUDIO_EXTENSIONS:
        return "audio"
    if extension in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(f"Unsupported file type: {extension}")


def describe_image(path: Path, source: str, timestamp: float | None = None) -> Document:
    client = OpenAI()
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe this image for retrieval. Include visible objects, people, "
                            "setting, charts, diagrams, labels, and all readable text. Be factual "
                            "and detailed."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                    },
                ],
            }
        ],
        temperature=0,
    )
    metadata = {"source": source, "modality": "image" if timestamp is None else "video_frame"}
    if timestamp is not None:
        metadata["timestamp"] = timestamp
    return Document(page_content=response.choices[0].message.content or "", metadata=metadata)


def transcription_documents(path: Path, source: str, modality: str = "audio") -> list[Document]:
    client = OpenAI()
    with path.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model=TRANSCRIPTION_MODEL,
            file=audio_file,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    segments = getattr(transcription, "segments", None) or []
    documents = []
    for segment in segments:
        text = getattr(segment, "text", "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "modality": modality,
                    "start_time": float(getattr(segment, "start", 0)),
                    "end_time": float(getattr(segment, "end", 0)),
                },
            )
        )

    if documents:
        return documents

    text = getattr(transcription, "text", "").strip()
    return [Document(page_content=text, metadata={"source": source, "modality": modality})] if text else []


def run_ffmpeg(arguments: list[str]) -> None:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *arguments]
    subprocess.run(command, check=True, capture_output=True, text=True)


def video_documents(path: Path) -> list[Document]:
    documents = []
    with tempfile.TemporaryDirectory(prefix="multimodal-rag-") as temp_dir:
        temp_path = Path(temp_dir)
        audio_path = temp_path / "audio.mp3"
        try:
            run_ffmpeg(["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(audio_path)])
            documents.extend(transcription_documents(audio_path, path.name, modality="video_audio"))
        except subprocess.CalledProcessError:
            pass

        frame_pattern = temp_path / "frame_%04d.jpg"
        run_ffmpeg(
            [
                "-i",
                str(path),
                "-vf",
                f"fps=1/{VIDEO_FRAME_INTERVAL}",
                "-frames:v",
                str(VIDEO_MAX_FRAMES),
                str(frame_pattern),
            ]
        )
        for index, frame_path in enumerate(sorted(temp_path.glob("frame_*.jpg"))):
            timestamp = float(index * VIDEO_FRAME_INTERVAL)
            documents.append(describe_image(frame_path, path.name, timestamp=timestamp))

    return documents
