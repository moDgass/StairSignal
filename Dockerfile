FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api.py data.py prediction.py features.py model.npz model.json ./
COPY site/pocket.json site/transfer.json ./site/
USER 10001
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
