# main.py - CV Değerlendirme Sistemi Backend
# Bağımlılıklar: pip install fastapi uvicorn pdfminer.six scikit-learn python-multipart
from database import sonuc_kaydet, sonuclari_getir
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import io

from pdf_parser import extract_text_from_pdf
from nlp_model import CVMatcher

app = FastAPI(title="CV Değerlendirme API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Production'da spesifik origin kullanın
    allow_methods=["*"],
    allow_headers=["*"],
)

matcher = CVMatcher()


# ── Request / Response modelleri ────────────────────────────────────────────

class EvaluationRequest(BaseModel):
    position: str
    skills: List[str]
    cv_texts: List[dict]  # [{"name": "Ahmet.pdf", "text": "..."}]


class CVResult(BaseModel):
    name: str
    score: int
    matched_skills: List[str]
    missing_skills: List[str]
    explanation: str


class EvaluationResponse(BaseModel):
    position: str
    results: List[CVResult]


# ── Endpointler ─────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "CV Değerlendirme API çalışıyor 🚀"}


@app.post("/evaluate", response_model=EvaluationResponse)
def evaluate_cvs(request: EvaluationRequest):
    """
    CV metinlerini iş kriterlerine göre değerlendirir.
    """
    if not request.skills:
        raise HTTPException(status_code=400, detail="En az bir yetenek seçilmeli.")
    if not request.cv_texts:
        raise HTTPException(status_code=400, detail="En az bir CV gerekli.")

    results = []
    for cv in request.cv_texts:
        result = matcher.evaluate(
            cv_text=cv["text"],
            position=request.position,
            required_skills=request.skills,
            cv_name=cv.get("name", "CV")
        )
        results.append(result)

    # Skora göre sırala (yüksekten düşüğe)
    results.sort(key=lambda x: x.score, reverse=True)

    return EvaluationResponse(position=request.position, results=results)


@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """
    PDF dosyasını yükler ve metin içeriğini döndürür.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Sadece PDF dosyaları kabul edilir.")

    content = await file.read()
    text = extract_text_from_pdf(io.BytesIO(content))

    if not text.strip():
        raise HTTPException(status_code=422, detail="PDF'den metin çıkarılamadı.")

    return {"filename": file.filename, "text": text, "char_count": len(text)}


@app.post("/evaluate-pdfs")
async def evaluate_pdfs(
    position: str,
    skills: str,  # "Python,React,SQL" şeklinde virgülle ayrılmış
    files: List[UploadFile] = File(...)
):
    """
    PDF dosyalarını direkt yükleyip değerlendirir.
    """
    skill_list = [s.strip() for s in skills.split(",") if s.strip()]
    cv_texts = []

    for f in files:
        content = await f.read()
        text = extract_text_from_pdf(io.BytesIO(content))
        cv_texts.append({"name": f.filename, "text": text})

    results = []
    for cv in cv_texts:
        result = matcher.evaluate(
            cv_text=cv["text"],
            position=position,
            required_skills=skill_list,
            cv_name=cv["name"]
        )
        results.append(result)

    results.sort(key=lambda x: x.score, reverse=True)
    # Firestore'a kaydet
    sonuc_kaydet(
    pozisyon=position,
    yetenekler=skill_list,
    sonuclar=[r.dict() for r in results]
    )
    return {"position": position, "results": [r.dict() for r in results]}
@app.get("/gecmis")
def gecmis_sonuclar():
    """
    Geçmiş değerlendirmeleri getirir.
    """
    return {"sonuclar": sonuclari_getir()}

# ── Uygulama başlatma ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
