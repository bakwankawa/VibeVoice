# Build context = repo root (parent of streaming-app)
FROM python:3.12-slim

WORKDIR /app

# Copy repo (pyproject, vibevoice, vllm_plugin, demo, streaming-app)
COPY pyproject.toml .
COPY vibevoice vibevoice
COPY vllm_plugin vllm_plugin
COPY demo demo
COPY streaming-app streaming-app

# Install VibeVoice from repo then app deps
RUN pip install --no-cache-dir -e . \
    && pip install --no-cache-dir -r streaming-app/requirements.txt

WORKDIR /app/streaming-app
ENV PYTHONPATH=/app
EXPOSE 5000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "5000"]
