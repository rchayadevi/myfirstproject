
import os
import io
import re
import time
from collections import Counter

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from google import genai
from google.genai import types


app = FastAPI(title="StudyGenius AI API")


# ---------------- DATABASE CONNECTION ----------------

DATABASE_URL = os.getenv("DATABASE_URL")

engine = None

if DATABASE_URL:
    if DATABASE_URL.startswith("postgresql://"):
        DATABASE_URL = DATABASE_URL.replace(
            "postgresql://",
            "postgresql+psycopg2://",
            1
        )

    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True
    )


# ---------------- GEMINI AI CONFIGURATION ----------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)


# ---------------- CORS ----------------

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


# ---------------- DATABASE TABLE ----------------

def create_tables():
    if engine is None:
        return

    with engine.begin() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS notes (
                id SERIAL PRIMARY KEY,
                title VARCHAR(255),
                content TEXT NOT NULL,
                summary TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """))


@app.on_event("startup")
def startup():
    if engine:
        create_tables()


# ---------------- REQUEST MODELS ----------------

class NotesRequest(BaseModel):
    text: str
    style: str = "bullets"


class DoubtRequest(BaseModel):
    question: str


# ---------------- AI DOUBT SOLVER ----------------

@app.post("/api/doubt")
def solve_doubt(request: DoubtRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter your question."
        )

    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    client = genai.Client(api_key=GEMINI_API_KEY)

    # Retry temporary Gemini errors up to 3 times.
    for attempt in range(1, 4):
        try:
            print(f"Gemini attempt {attempt}/3 using model {GEMINI_MODEL}")

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are StudyGenius AI, a friendly student tutor. "
                        "Explain answers in simple beginner-friendly English. "
                        "Use headings, bullet points and examples. "
                        "Give clear explanations useful for college students "
                        "and semester examinations."
                    ),
                    temperature=0.5,
                    max_output_tokens=1500
                )
            )

            answer = response.text

            if not answer:
                raise HTTPException(
                    status_code=502,
                    detail="AI did not generate an answer. Please try again."
                )

            return {
                "status": "success",
                "question": question,
                "answer": answer
            }

        except HTTPException:
            raise

        except Exception as error:
            error_text = str(error).upper()
            transient_error = any(
                marker in error_text
                for marker in (
                    "429", "500", "502", "503", "504",
                    "UNAVAILABLE", "RESOURCE_EXHAUSTED",
                    "INTERNAL", "DEADLINE_EXCEEDED"
                )
            )

            print(f"Gemini attempt {attempt}/3 failed: {error}")

            if transient_error and attempt < 3:
                wait_seconds = attempt * 2
                print(f"Gemini is temporarily busy. Retrying in {wait_seconds} seconds...")
                time.sleep(wait_seconds)
                continue

            if transient_error:
                raise HTTPException(
                    status_code=503,
                    detail="Gemini is temporarily busy. Please wait a little and try again."
                )

            raise HTTPException(
                status_code=502,
                detail="Gemini AI service error. Check the API key, model access and Render logs."
            )


# ---------------- SUMMARY LOGIC ----------------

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


def make_summary(text_content: str, style: str) -> str:

    text_content = text_content.strip()

    if not text_content:
        raise HTTPException(
            status_code=400,
            detail="Please provide some notes."
        )

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", text_content)
        if s.strip()
    ]

    words = re.findall(
        r"[A-Za-z][A-Za-z'-]*",
        text_content.lower()
    )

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

        terms = [
            word for word, _
            in frequencies.most_common(10)
        ]

        return (
            "STUDY NOTES\n\n"
            + "\n".join(
                f"{i}. {sentence}"
                for i, sentence in enumerate(selected, 1)
            )
            + "\n\nKEY TERMS\n"
            + (
                ", ".join(terms)
                if terms else "No key terms detected."
            )
        )

    return (
        "KEY POINTS\n\n"
        + "\n".join(
            f"â€¢ {sentence}"
            for sentence in selected
        )
    )


# ---------------- HOME AND HEALTH ----------------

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


# ---------------- DATABASE HEALTH ----------------

@app.get("/api/db-health")
def database_health():

    if engine is None:
        raise HTTPException(
            status_code=500,
            detail="DATABASE_URL is not configured."
        )

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "success",
            "message": "Supabase database connected successfully!"
        }

    except SQLAlchemyError:
        raise HTTPException(
            status_code=500,
            detail="Database connection failed. Check Render logs and DATABASE_URL."
        )


# ---------------- NOTES SUMMARIZER ----------------

@app.post("/api/summarize")
def summarize(request: NotesRequest):

    summary = make_summary(
        request.text,
        request.style
    )

    if engine:
        try:
            with engine.begin() as connection:

                connection.execute(
                    text("""
                        INSERT INTO notes (title, content, summary)
                        VALUES (:title, :content, :summary)
                    """),
                    {
                        "title": "Text Notes",
                        "content": request.text,
                        "summary": summary
                    }
                )

        except SQLAlchemyError:
            raise HTTPException(
                status_code=500,
                detail="Could not save notes to database."
            )

    return {
        "summary": summary
    }


# ---------------- FILE SUMMARIZER ----------------

@app.post("/api/summarize-file")
async def summarize_file(
    file: UploadFile = File(...),
    style: str = Form("bullets")
):

    filename = (file.filename or "").lower()

    content = await file.read()

    if filename.endswith(".txt"):

        text_content = content.decode(
            "utf-8-sig",
            errors="replace"
        )

    elif filename.endswith(".pdf"):

        try:
            from pypdf import PdfReader

            reader = PdfReader(
                io.BytesIO(content)
            )

            text_content = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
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

    if not text_content.strip():

        raise HTTPException(
            status_code=400,
            detail="The file contains no extractable text."
        )

    summary = make_summary(
        text_content,
        style
    )

    if engine:
        try:
            with engine.begin() as connection:

                connection.execute(
                    text("""
                        INSERT INTO notes (title, content, summary)
                        VALUES (:title, :content, :summary)
                    """),
                    {
                        "title": file.filename or "Uploaded File",
                        "content": text_content,
                        "summary": summary
                    }
                )

        except SQLAlchemyError:
            raise HTTPException(
                status_code=500,
                detail="Could not save file notes to database."
            )

    return {
        "summary": summary
    }


# ---------------- AI QUESTION GENERATOR ----------------

class QuestionRequest(BaseModel):
    topic: str
    question_type: str = "Mixed questions"


@app.post("/api/generate-questions")
def generate_questions(data: QuestionRequest):

    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    topic = data.topic.strip()

    if not topic:
        raise HTTPException(
            status_code=400,
            detail="Please enter a topic."
        )

    prompt = f"""
You are StudyGenius AI, a helpful college exam preparation assistant.

Generate 10 exam practice questions for this topic: {topic}

Question type: {data.question_type}

Instructions:
- Use simple English.
- Make questions suitable for college students.
- Give clear numbering.
- Generate 10 useful questions.
- For MCQs, provide four options and the correct answer.
- For other types, provide only questions.
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if not response.text:
            raise HTTPException(
                status_code=502,
                detail="AI did not generate questions. Please try again."
            )

        return {
            "status": "success",
            "topic": topic,
            "question_type": data.question_type,
            "questions": response.text
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"Question Generator Error: {error}")
        raise HTTPException(
            status_code=503,
            detail="Question generation is temporarily unavailable. Please try again."
        )
