FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOPIC_MODEL_PATH=/app/model.pkl

WORKDIR /app

# Install uv and use it to resolve project deps fast.
RUN pip install --no-cache-dir uv==0.5.*

COPY requirements.txt /app/requirements.txt
RUN uv pip install --system -r /app/requirements.txt

COPY topic_modeling /app/topic_modeling
COPY pyproject.toml README.md /app/

# Pre-train an LDA model on the bundled 4-topic corpus so the container
# can serve `/topics` and `/transform` immediately on first request.
RUN python -m topic_modeling train --method lda --n-topics 4 --out /app/model.pkl

EXPOSE 8000

CMD ["uvicorn", "topic_modeling.api:app", "--host", "0.0.0.0", "--port", "8000"]
