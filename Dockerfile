FROM python:3.13-slim
WORKDIR /app
ENV PYTHONPATH=/app/src
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src
COPY sql sql
RUN python -m abuse_eval.train
EXPOSE 8000
CMD ["uvicorn", "abuse_eval.api:app", "--host", "0.0.0.0", "--port", "8000"]
