FROM python:3.12-slim

WORKDIR /app
COPY . /app
ENV PYTHONUNBUFFERED=1 PORT=7860
EXPOSE 7860
CMD ["python", "demo/app.py"]
