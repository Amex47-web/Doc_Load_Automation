FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng tesseract-ocr-mal \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only PyTorch keeps the image much smaller.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY docload ./docload
# Mount the fine-tuned classifier at /app/models/department_classifier and data at /app/data.
VOLUME ["/app/data", "/app/models"]
ENV DATA_DIR=/app/data
EXPOSE 8000
CMD ["python", "-m", "docload", "serve", "--host", "0.0.0.0", "--port", "8000"]
