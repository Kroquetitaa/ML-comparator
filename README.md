# 🧠 ML Sentiment Lab

Clasificador de sentimientos que compara **3 algoritmos de Machine Learning** en tiempo real, potenciado por la API de Claude.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square&logo=fastapi)
![Anthropic](https://img.shields.io/badge/Claude-API-orange?style=flat-square)

---

## ¿Qué hace?

Escribe cualquier frase y los 3 modelos compiten para clasificarla como **positivo** o **negativo**, mostrando:

- Porcentaje de confianza de cada modelo
- Razonamiento de por qué llegó a esa conclusión
- Ganador 🏆 con mayor confianza

## Modelos incluidos

| Modelo | Descripción |
|---|---|
| 🔵 Naive Bayes | Probabilidad por palabra, muy rápido |
| 🌲 Random Forest | 100 árboles de decisión votando |
| ⚡ SVM | Separa clases con hiperplano óptimo |

---

## Instalación

**1. Clona el repositorio**
```bash
git clone https://github.com/tuusuario/ml-sentiment-lab
cd ml-sentiment-lab
```

**2. Instala dependencias**
```bash
pip3 install fastapi uvicorn anthropic
```

**3. Configura tu API key de Anthropic**
```bash
# Mac/Linux
export ANTHROPIC_API_KEY=sk-ant-...

# Windows
set ANTHROPIC_API_KEY=sk-ant-...
```

Obtén tu API key en [console.anthropic.com](https://console.anthropic.com)

---

## Uso

**Arrancar el servidor**
```bash
uvicorn server:app --reload --port 3000
```

**Abrir en el navegador**
```
http://localhost:3000
```

---

## Estructura del proyecto

```
ml-sentiment-lab/
├── index.html       # Frontend
├── server.py        # Backend FastAPI
└── README.md
```

## Cómo funciona

```
Navegador → FastAPI (server.py) → Claude API → Resultados → UI
```

El frontend envía el texto al backend, que lo manda a Claude simulando los 3 algoritmos ML y devuelve los resultados en JSON.

---

## Requisitos

- Python 3.8+
- API key de Anthropic