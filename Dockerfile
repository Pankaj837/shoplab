# ShipIt API image. Works locally (docker run -p 8000:8000) and on AWS Lambda (through the web adapter).
# Docker is not installed on the author's laptop: GitHub builds it, see .github/workflows/container.yml.
FROM public.ecr.aws/docker/library/python:3.12-slim

COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8000 HF_HOME=/opt/hf GP_STATE_DIR=/tmp
WORKDIR /app

# LightGBM needs the OpenMP library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-api.txt

# Bake the small embedding model into the image, so nothing is downloaded at run time.
# Same pinned version the code asks for (src/common/hub.py), otherwise the offline image could not find it.
COPY src/common/hub.py src/common/hub.py
RUN python -c "from src.common.hub import revision; from sentence_transformers import SentenceTransformer; \
m = 'sentence-transformers/all-MiniLM-L6-v2'; SentenceTransformer(m, revision=revision(m))"
ENV HF_HUB_OFFLINE=1

COPY src/ src/
COPY 3-shoppilot/knowledge/ 3-shoppilot/knowledge/
COPY models/*.joblib models/autocomplete.pt models/
COPY models/distilbert_sentiment/ models/distilbert_sentiment/
COPY data/processed/store.db data/processed/store.db

RUN useradd --system app
USER app

CMD ["python", "-m", "uvicorn", "src.shipit.api:app", "--host", "0.0.0.0", "--port", "8000"]
