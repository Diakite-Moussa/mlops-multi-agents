FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.162.2 \
    uvicorn==0.54.0 \
    pydantic==2.14.2 \
    minio==7.2.20 \
    joblib==1.6.0 \
    scikit-learn==1.9.1 \
    pandas==3.1.1 \
    numpy==2.5.4

COPY app.py /app/app.py

RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]