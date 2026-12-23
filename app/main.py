import os
import tempfile
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import config as C, extract, chunker, llm, store, rag, images


app = FastAPI(title="AI Tutor")

app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")

IMAGES = images.load_images()
IMG_VECS = None  # built lazily on first use so the server starts even if Ollama is slow


@app.exception_handler(llm.ModelUnavailable)
def model_unavailable(request: Request, exc: llm.ModelUnavailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/")
def home():
    return FileResponse(C.STATIC_DIR / "index.html")


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")

    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)

    if len(data) > limit:
        raise HTTPException(413, f"PDF larger than {C.MAX_PDF_MB} MB")

    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
        path = t.name

    try:
        pages = extract.extract_pages(path)

    except ValueError as e:
        raise HTTPException(422, str(e))

    finally:
        os.unlink(path)

    chunks = chunker.chunk_pages(pages)

    if not chunks:
        raise HTTPException(422, "No usable text found")

    vecs = llm.embed_chunks(chunks)
    topic_id = uuid.uuid4().hex[:12]

    store.save(topic_id, chunks, vecs)

    return {
        "topicId": topic_id,
        "pages": len(pages),
        "chunks": len(chunks),
    }


class ChatIn(BaseModel):
    topicId: str = ""
    question: str = Field(min_length=2, max_length=500)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question):
        question = question.strip()
        if len(question) < 2:
            raise ValueError("Enter a question of at least 2 characters")
        return question


@app.post("/chat")
def chat(body: ChatIn):
    global IMG_VECS

    if not body.topicId:
        raise HTTPException(404, "Upload a PDF before asking a question")

    try:
        t = store.load(body.topicId)

    except ValueError:
        raise HTTPException(400, "Invalid topicId")

    if t is None:
        raise HTTPException(404, "Unknown topicId - upload a PDF first")

    chunks, vecs = t

    q = body.question
    try:
        res = rag.answer(q, chunks, vecs)
    except rag.EmbeddingMismatch as exc:
        raise HTTPException(409, "The embedding model changed. Upload this PDF again.") from exc

    img = None
    if res["grounded"] and IMAGES:
        if IMG_VECS is None:
            IMG_VECS = images.build_image_index(IMAGES)
        img = images.pick_image(q, res["answer"], IMAGES, IMG_VECS)

    return {
        "answer": res["answer"],
        "image": img,
        "sources": res["sources"],
        "debug": {
            "top_score": round(res["top_score"], 3)
        },
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    try:
        t = store.load(topic_id)

    except ValueError:
        raise HTTPException(400, "Invalid topicId")

    if t is None:
        raise HTTPException(404, "Unknown topicId")

    return [
        {
            **i,
            "url": f"/static/images/{i['filename']}",
        }
        for i in IMAGES
    ]
