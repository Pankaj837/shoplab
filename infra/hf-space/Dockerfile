FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 1000 app && chown -R app /app
USER app
ENV PYTHONPATH=/app
CMD ["streamlit", "run", "src/storebrain/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
