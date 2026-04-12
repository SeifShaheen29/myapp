FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install deps first for better layer caching
COPY ml_agent/requirements.txt /app/ml_agent/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/ml_agent/requirements.txt

# Copy source
COPY ml_agent /app/ml_agent

# Train model at build time so the image ships ready-to-serve.
# Replace with a COPY of a pre-trained artifact if you train elsewhere.
RUN python -m ml_agent.train

EXPOSE 8000

CMD ["uvicorn", "ml_agent.app:app", "--host", "0.0.0.0", "--port", "8000"]
