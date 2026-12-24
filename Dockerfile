FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-inference.txt .
RUN pip install --no-cache-dir -r requirements-inference.txt

COPY App.py .
COPY config/data_validation_config.yaml config/prediction_config.yaml config/logger_config.yaml ./config/
COPY src/student_perform/__init__.py ./src/student_perform/
COPY src/student_perform/pipeline/__init__.py src/student_perform/pipeline/predict_pipeline.py ./src/student_perform/pipeline/
COPY src/student_perform/components/__init__.py src/student_perform/components/data_validation.py ./src/student_perform/components/
COPY src/student_perform/utils/__init__.py src/student_perform/utils/logger.py src/student_perform/utils/utils.py ./src/student_perform/utils/
COPY artifacts/models/model.pkl artifacts/models/preprocessor.pkl ./artifacts/models/

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p artifacts/logs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "App:app", "--host", "0.0.0.0", "--port", "8000"]
