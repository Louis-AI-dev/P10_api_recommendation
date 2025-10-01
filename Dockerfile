# =====================
# Étape 1 : Build
# =====================
FROM python:3.9-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc gfortran \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Installer dans un dossier spécifique (wheels compilés ici)
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# =====================
# Étape 2 : Runtime (léger)
# =====================
FROM python:3.9-slim

WORKDIR /app

# Copier seulement les dépendances compilées
COPY --from=builder /install /usr/local

# Copier ton projet
COPY . .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
