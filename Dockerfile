FROM python:3.12-slim

WORKDIR /app

# Dépendances de l'API uniquement (ni MLflow, ni Airflow)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code de l'API et modèle exporté
COPY src/app.py src/app.py
COPY model/ model/

RUN useradd --create-home api
USER api

EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
