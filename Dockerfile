FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install the dependencies declared by this repository.
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy the application and its runtime assets.
COPY . .

# Flask application port.
EXPOSE 5000

# Bind to all interfaces so the container port mapping is reachable.
CMD ["python", "-c", "from app import app; app.run(host='0.0.0.0', port=5000, threaded=True)"]
