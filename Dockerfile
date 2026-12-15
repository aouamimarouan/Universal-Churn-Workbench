FROM python:3.13-slim

# System runtime dependency required by XGBoost and LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# Install Python dependencies first for better layer caching
COPY requirements-colab.txt requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code, preloaded models, and sample datasets
COPY .streamlit/ ./.streamlit/
COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/
COPY scripts/start.sh ./start.sh

# Ensure LF line endings and writable directories for live domain training
RUN sed -i 's/\r$//' /app/start.sh \
    && chmod +x /app/start.sh \
    && chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    CHURN_API_URL=http://127.0.0.1:8000

EXPOSE 7860

CMD ["/app/start.sh"]
