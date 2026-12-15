
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from collections import Counter
import re
import io

app = FastAPI(title="StudyGenius AI API")

# Allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://192.168.1.107:5500",
        "https://myfirstproject-k6fc.netlify.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

class NotesRequest(BaseModel):
    text: str
    style: str = "bullets"


STOP_WORDS = {
    "the", "and", "for", "that", "with", "this", "from",
    "are", "was", "were", "into", "their", "there",
    "which", "when", "what", "where", "will", "would",
    "should", "could", "have", "has", "had", "been",
    "being", "also", "than", "then", "them", "they",
    "you", "your", "its", "it's", "but", "not", "can",
    "may", "might", "about", "such", "these", "those",
    "each", "because", "through", "between", "within",
    "using", "used", "use", "a", "an", "of", "to",
    "in", "on", "at", "by", "as", "is", "it", "or",
    "be", "if", "we", "i"
}


def make_summary(text: str, style: str) -> str:
    text = text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please provide some notes."
        )

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", text)
        if s.strip()
    ]

    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower())

    frequencies = Counter(
        w for w in words
        if w not in STOP_WORDS and len(w) > 2
    )

    scored = []

    for index, sentence in enumerate(sentences):
        sentence_words = re.findall(
            r"[A-Za-z][A-Za-z'-]*",
            sentence.lower()
        )

        score = sum(
            frequencies[w]
            for w in sentence_words
            if w in frequencies
        )

        score = score / max(len(sentence_words), 1)
        scored.append((score, index, sentence))

    count = max(
        1,
        min(len(sentences), round(len(sentences) * 0.35))
    )

    chosen = sorted(
        sorted(scored, reverse=True)[:count],
        key=lambda item: item[1]
    )

    selected = [item[2] for item in chosen]

    if style == "short":
        return "SHORT SUMMARY\n\n" + " ".join(selected)

    if style == "study":
        terms = [word for word, _ in frequencies.most_common(10)]

        return (
            "STUDY NOTES\n\n"
            + "\n".join(
                f"{i}. {sentence}"
                for i, sentence in enumerate(selected, 1)
            )
            + "\n\nKEY TERMS\n"
            + (", ".join(terms) if terms else "No key terms detected.")
        )

    return (
        "KEY POINTS\n\n"
        + "\n".join(f"• {sentence}" for sentence in selected)
    )


@app.get("/")
def home():
    return {
        "message": "StudyGenius AI Backend Connected Successfully!"
    }


@app.get("/api/health")
def health():
    return {
        "status": "success",
        "message": "Frontend and Backend are communicating!"
    }


@app.post("/api/summarize")
def summarize(request: NotesRequest):
    return {
        "summary": make_summary(request.text, request.style)
    }


@app.post("/api/summarize-file")
async def summarize_file(
    file: UploadFile = File(...),
    style: str = Form("bullets")
):
    filename = (file.filename or "").lower()
    content = await file.read()

    if filename.endswith(".txt"):
        text = content.decode("utf-8-sig", errors="replace")

    elif filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        except ImportError:
            raise HTTPException(
                status_code=500,
                detail="PDF support is not installed. Install pypdf."
            )

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Could not read this PDF."
            )

    else:
        raise HTTPException(
            status_code=400,
            detail="Please upload a .txt or .pdf file."
        )

    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="The file contains no extractable text."
        )

    return {
        "summary": make_summary(text, style)
    }
