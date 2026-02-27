"""
🧠 ML Sentiment Lab - Backend FastAPI
Ejecutar: uvicorn server:app --reload --port 3000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import anthropic
import json
import os

app = FastAPI()

# CORS para que el frontend pueda llamar al backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir archivos estáticos (el index.html)
app.mount("/static", StaticFiles(directory="."), name="static")

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


class AnalyzeRequest(BaseModel):
    text: str


@app.get("/")
def root():
    return FileResponse("index.html")


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    prompt = f"""Eres un sistema de análisis de sentimientos ML. Analiza este texto: "{req.text}"

Simula 3 algoritmos ML clásicos y devuelve SOLO un JSON con este formato exacto (sin markdown, sin explicación):
{{
  "naive_bayes": {{
    "sentiment": "positivo" o "negativo",
    "positivo": 0-100,
    "negativo": 0-100,
    "reasoning": "breve explicación de 1 línea de por qué Naive Bayes llegó a esta conclusión"
  }},
  "random_forest": {{
    "sentiment": "positivo" o "negativo",
    "positivo": 0-100,
    "negativo": 0-100,
    "reasoning": "breve explicación de 1 línea de por qué Random Forest llegó a esta conclusión"
  }},
  "svm": {{
    "sentiment": "positivo" o "negativo",
    "positivo": 0-100,
    "negativo": 0-100,
    "reasoning": "breve explicación de 1 línea de por qué SVM llegó a esta conclusión"
  }}
}}

Asegúrate que positivo + negativo = 100 en cada modelo. Responde SOLO con el JSON."""

    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}]
    )

    raw = message.content[0].text.strip()
    clean = raw.replace("```json", "").replace("```", "").strip()
    result = json.loads(clean)
    return result