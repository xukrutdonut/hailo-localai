FROM debian:trixie-slim

# Raspberry Pi archive keyring – provides python3-hailort, python3-picamera2, etc.
COPY raspberrypi-archive-keyring.pgp /usr/share/keyrings/raspberrypi-archive-keyring.pgp
RUN echo "deb [signed-by=/usr/share/keyrings/raspberrypi-archive-keyring.pgp] \
    http://archive.raspberrypi.com/debian/ trixie main" \
    > /etc/apt/sources.list.d/raspi.list

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-hailort \
        python3-picamera2 \
        python3-flask \
        python3-numpy \
        python3-pil \
        python3-opencv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY hailo_vision_service.py /app/

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

CMD ["python3", "hailo_vision_service.py"]
