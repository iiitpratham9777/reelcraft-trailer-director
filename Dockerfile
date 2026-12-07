FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY trailer_director ./trailer_director
ENV TD_WORKDIR=/data TD_WORKERS=4
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "--factory", "trailer_director.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
