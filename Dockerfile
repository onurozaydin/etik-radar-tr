FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY artifacts ./artifacts
ENV PYTHONPATH=/app/src
ENV ETIK_RADAR_MODEL=/app/artifacts/model.joblib
EXPOSE 8000
CMD ["uvicorn", "etik_radar.api:app", "--host", "0.0.0.0", "--port", "8000"]

