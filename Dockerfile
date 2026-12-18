FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md ./
COPY aim_mapper aim_mapper
COPY models models
RUN pip install --no-cache-dir -e ".[api]" && useradd --create-home app && mkdir storage && chown app storage
USER app
EXPOSE 8000
CMD ["uvicorn", "aim_mapper.api:app", "--host", "0.0.0.0", "--port", "8000"]
