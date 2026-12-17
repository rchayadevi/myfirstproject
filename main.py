
import os
import json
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


# ---------------- CORS ----------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://192.168.1.107:5500",
        "https://myfirstproject-k6fc.netlify.app",
        "https://rchayadevi.github.io",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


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

    engine = create_engine(DATABASE_URL, pool_pre_ping=True)


# ---------------- GEMINI AI CONFIGURATION ----------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ---------------- DATABASE TABLES ----------------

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

        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS student_tasks (
                id SERIAL PRIMARY KEY,
                student_id VARCHAR(100) NOT NULL,
                task_type VARCHAR(100) NOT NULL,
                input_text TEXT,
                output_text TEXT,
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


class QuestionRequest(BaseModel):
    topic: str
    question_type: str = "Mixed questions"


class QuizRequest(BaseModel):
    topic: str = ""
    content: str = ""
    question_count: int = 5
    difficulty: str = "Medium"


class ActivityRequest(BaseModel):
    student_id: str
    task_type: str
    input_text: str = ""
    output_text: str = ""


# ---------------- SAVE STUDENT ACTIVITIES ----------------

@app.post("/api/save-task")
def save_student_task(request: ActivityRequest):

    if engine is None:
        raise HTTPException(
            status_code=500,
            detail="Database is not configured."
        )

    student_id = request.student_id.strip()
    task_type = request.task_type.strip()

    if not student_id or not task_type:
        raise HTTPException(
            status_code=400,
            detail="Student ID and task type are required."
        )

    if len(student_id) > 100 or len(task_type) > 100:
        raise HTTPException(
            status_code=400,
            detail="Student ID or task type is too long."
        )

    try:
        with engine.begin() as connection:
            result = connection.execute(
                text("""
                    INSERT INTO student_tasks
                    (student_id, task_type, input_text, output_text)
                    VALUES
                    (:student_id, :task_type, :input_text, :output_text)
                    RETURNING id
                """),
                {
                    "student_id": student_id,
                    "task_type": task_type,
                    "input_text": request.input_text,
                    "output_text": request.output_text
                }
            )

            task_id = result.scalar()

        return {
            "status": "success",
            "message": "Student activity saved successfully.",
            "task_id": task_id
        }

    except SQLAlchemyError as error:
        print("Save task database error:", error)
        raise HTTPException(
            status_code=500,
            detail="Could not save student activity."
        )


# ---------------- VIEW SAVED ACTIVITIES ----------------

@app.get("/api/student-tasks")
def get_student_tasks(student_id: str = None):

    if engine is None:
        raise HTTPException(
            status_code=500,
            detail="Database is not configured."
        )

    try:
        with engine.connect() as connection:

            if student_id:
                result = connection.execute(
                    text("""
                        SELECT id, student_id, task_type,
                               input_text, output_text, created_at
                        FROM student_tasks
                        WHERE student_id = :student_id
                        ORDER BY created_at DESC
                    """),
                    {"student_id": student_id}
                )
            else:
                result = connection.execute(
                    text("""
                        SELECT id, student_id, task_type,
                               input_text, output_text, created_at
                        FROM student_tasks
                        ORDER BY created_at DESC
                    """)
                )

            tasks = [
                dict(row)
                for row in result.mappings().all()
            ]

        for task in tasks:
            if task.get("created_at"):
                task["created_at"] = task["created_at"].isoformat()

        return {
            "status": "success",
            "count": len(tasks),
            "tasks": tasks
        }

    except SQLAlchemyError as error:
        print("Get tasks database error:", error)
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve student activities."
        )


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
                time.sleep(attempt * 2)
                continue

            if transient_error:
                raise HTTPException(
                    status_code=503,
                    detail="Gemini is temporarily busy. Please try again."
                )

            raise HTTPException(
                status_code=502,
                detail="Gemini AI service error. Check API key and Render logs."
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
            f"• {sentence}"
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

    except SQLAlchemyError as error:
        print("Database health error:", error)
        raise HTTPException(
            status_code=500,
            detail="Database connection failed. Check DATABASE_URL."
        )


# ---------------- NOTES SUMMARIZER ----------------

@app.post("/api/summarize")
def summarize(request: NotesRequest):

    summary = make_summary(request.text, request.style)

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

        except SQLAlchemyError as error:
            print("Notes database error:", error)
            raise HTTPException(
                status_code=500,
                detail="Could not save notes to database."
            )

    return {"summary": summary}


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

            reader = PdfReader(io.BytesIO(content))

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

    summary = make_summary(text_content, style)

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

        except SQLAlchemyError as error:
            print("File notes database error:", error)
            raise HTTPException(
                status_code=500,
                detail="Could not save file notes to database."
            )

    return {"summary": summary}


# ---------------- AI QUESTION GENERATOR ----------------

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

    selected_type = data.question_type.strip().lower()

    if "10-mark" in selected_type or "10 mark" in selected_type:
        type_instructions = """
Create EXACTLY 10 LONG-ANSWER questions, each suitable for a 10-mark college or semester examination.
Every item must be a descriptive theory question.
Use wording such as Explain, Discuss, Describe, Compare, or Elaborate.
Do NOT include MCQs, options, answers, True/False, or short-answer questions.
Output only the 10 numbered questions.
"""
    elif "5-mark" in selected_type or "5 mark" in selected_type:
        type_instructions = """
Create EXACTLY 10 descriptive questions suitable for a 5-mark college examination.
Do NOT include MCQs, options, answers, True/False, or 10-mark questions.
Output only the 10 numbered questions.
"""
    elif "2-mark" in selected_type or "2 mark" in selected_type:
        type_instructions = """
Create EXACTLY 10 short-answer questions suitable for a 2-mark college examination.
Do NOT include MCQs, options, answers, True/False, or long-answer questions.
Output only the 10 numbered questions.
"""
    elif "mcq" in selected_type:
        type_instructions = """
Create EXACTLY 10 multiple-choice questions.
Each question must have four options labelled A, B, C, and D, followed by the correct answer.
"""
    else:
        type_instructions = """
Create 10 varied practice questions using a balanced mix of MCQs, short-answer, and descriptive questions.
For each MCQ, include four options and the correct answer.
Clearly label each question type.
"""

    prompt = f"""
You are StudyGenius AI, a helpful college exam preparation assistant.
Topic: {topic}
Selected question type: {data.question_type}

Follow these instructions strictly:
{type_instructions}

General instructions:
- Use simple, clear English.
- Make questions relevant to the topic and suitable for college students.
- Number questions from 1 to 10.
- Do not add an introduction or conclusion.
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=3000
            )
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
        print("Question Generator Error:", error)
        raise HTTPException(
            status_code=503,
            detail="Question generation is temporarily unavailable."
        )


# ---------------- SMART QUIZ ----------------

def create_quiz_from_content(
    source_text: str,
    topic: str,
    question_count: int,
    difficulty: str
):

    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    source_text = (source_text or "").strip()
    topic = (topic or "").strip()

    if not source_text:
        raise HTTPException(
            status_code=400,
            detail="Please provide a topic or study material."
        )

    if len(source_text) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please enter more study material."
        )

    source_text = source_text[:30000]

    prompt = f"""
You are StudyGenius AI, a careful college-level quiz creator.
Create exactly {question_count} multiple-choice questions at {difficulty} difficulty.
If the supplied text is study material, base questions ONLY on that material.
If it is a short topic name, use accurate general knowledge.

Return valid JSON only:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer": "A",
      "explanation": "Short explanation"
    }}
  ]
}}

Rules:
- Exactly four distinct options per question.
- answer must be A, B, C, or D.
- Use simple English.
- Do not include markdown fences or extra text.

TOPIC: {topic or 'Use supplied material'}
STUDY MATERIAL:
{source_text}
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4,
                max_output_tokens=3500
            )
        )

        raw = (response.text or "").strip()

        if not raw:
            raise HTTPException(
                status_code=502,
                detail="AI did not create quiz questions."
            )

        quiz_result = json.loads(raw)
        questions = (
            quiz_result.get("questions", [])
            if isinstance(quiz_result, dict)
            else quiz_result
        )

        if not isinstance(questions, list) or not questions:
            raise ValueError("No questions list found.")

        cleaned = []

        for item in questions[:question_count]:
            if not isinstance(item, dict):
                continue

            question = str(item.get("question", "")).strip()
            options = item.get("options", [])
            answer = str(item.get("answer", "")).strip().upper()
            explanation = str(item.get("explanation", "")).strip()

            if (
                question
                and isinstance(options, list)
                and len(options) == 4
                and answer in {"A", "B", "C", "D"}
            ):
                cleaned.append({
                    "question": question,
                    "options": [str(option) for option in options],
                    "answer": answer,
                    "explanation": (
                        explanation
                        or "Review the related point in your study material."
                    )
                })

        if not cleaned:
            raise ValueError("No valid questions were returned.")

        return {
            "status": "success",
            "topic": topic,
            "difficulty": difficulty,
            "questions": cleaned
        }

    except HTTPException:
        raise

    except Exception as error:
        print("Smart Quiz generation error:", error)
        raise HTTPException(
            status_code=503,
            detail="Could not generate the quiz. Please try again."
        )


@app.post("/api/generate-quiz")
def generate_quiz(data: QuizRequest):

    source_text = data.content.strip() or data.topic.strip()

    return create_quiz_from_content(
        source_text=source_text,
        topic=data.topic,
        question_count=max(3, min(data.question_count, 15)),
        difficulty=data.difficulty
    )


@app.post("/api/generate-quiz-file")
async def generate_quiz_file(
    file: UploadFile = File(...),
    question_count: int = Form(5),
    difficulty: str = Form("Medium")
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

            reader = PdfReader(io.BytesIO(content))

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
            detail="Please upload a .pdf or .txt file."
        )

    if not text_content.strip():
        raise HTTPException(
            status_code=400,
            detail="No selectable text was found in this file."
        )

    return create_quiz_from_content(
        source_text=text_content,
        topic=file.filename or "Uploaded study material",
        question_count=max(3, min(question_count, 15)),
        difficulty=difficulty
    )
