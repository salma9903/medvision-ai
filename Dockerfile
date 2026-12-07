FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Uniquement ce qui sert au serving (pas les données ni les notebooks)
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY models/ models/
COPY reports/ reports/
COPY MODEL_CARD.md .

# Utilisateur non-root (bonne pratique)
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
# Commande par défaut : l'API (Streamlit est lancé via docker-compose)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
