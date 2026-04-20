# hailo-localai

Dockerized **Hailo-8L** vision backend for [LocalAI](https://localai.io/), running on **Raspberry Pi 5**.

Performs real-time YOLOv8s object detection on the Hailo AI Kit accelerator and exposes it as an OpenAI-compatible API that LocalAI can use as an external gRPC backend.

---

## Architecture

```
LocalAI (Docker Swarm)
    │
    │  gRPC (backend.proto)
    ▼
hailo-vision-grpc  :50051   ← LocalAI external gRPC backend
    │
    │  HTTP (OpenAI-compatible)
    ▼
hailo-vision-http  :8080    ← Flask + Hailo-8L YOLOv8s inference
    │
    │  PCIe / /dev/hailo0
    ▼
Hailo-8L AI Kit (yolov8s_h8l.hef · COCO-80)
```

Both services run via `docker compose` with `restart: unless-stopped` on the Pi.

---

## Requirements

- Raspberry Pi 5 with [Hailo AI Kit](https://www.raspberrypi.com/products/ai-kit/) (Hailo-8L)
- Raspberry Pi OS Bookworm / Debian Trixie with `hailort` drivers installed
- Docker + Docker Compose
- LocalAI v4+ (can be remote) with `LOCALAI_EXTERNAL_GRPC_BACKENDS` support

---

## Quick start

### 1 · Clone and build on the Pi

```bash
git clone https://github.com/xukrutdonut/hailo-localai.git
cd hailo-localai
sudo docker compose up -d --build
```

The first build installs Raspbian packages (`python3-hailort`, `python3-picamera2`, etc.) and may take a few minutes.

### 2 · Verify the stack

```bash
sudo docker compose ps
# Both containers should show Up (healthy)

curl http://localhost:18080/health
```

> **Note on port 18080:** The HTTP service is mapped to host port **18080** instead of 8080 because Docker Swarm's ingress routing mesh reserves 8080 on all swarm nodes. The internal container port remains 8080; the gRPC bridge reaches it via the internal `hailo-net` bridge network.

### 3 · Register with LocalAI

Add the following environment variable to your LocalAI service (e.g. Docker Swarm stack):

```yaml
LOCALAI_EXTERNAL_GRPC_BACKENDS: "hailo-vision-v1:192.168.0.80:50051"
```

Replace `192.168.0.80` with your Pi's IP address.

### 4 · Deploy the model config

Copy `hailo-vision-v1.yaml` to LocalAI's models directory:

```bash
sudo cp hailo-vision-v1.yaml /path/to/localai/models/
```

### 5 · Test end-to-end

```bash
curl http://YOUR_LOCALAI_HOST:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hailo-vision-v1",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<BASE64>"}},
        {"type": "text", "text": "describe"}
      ]
    }]
  }'
```

Expected response:
```
Detected: 1 potted plant. Image size: 500×375 px.

- potted plant (confidence: 51%)  bbox=[375,71,444,173]
```

---

## Services

### `hailo-vision-http` (Dockerfile)

Flask service that runs YOLOv8s on the Hailo-8L and exposes an OpenAI-compatible REST API.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness probe – returns Hailo device status |
| `/v1/models` | GET | Lists available models |
| `/v1/chat/completions` | POST | Vision inference (accepts `image_url` content) |

**Environment variables:**

| Variable | Default | Description |
|---|---|---|
| `HAILO_HEF` | `/usr/share/hailo-models/yolov8s_h8l.hef` | Path to the HEF model file |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum detection confidence |

### `hailo-vision-grpc` (Dockerfile.grpc)

Lightweight gRPC bridge implementing LocalAI's [`backend.proto`](https://github.com/mudler/LocalAI/blob/master/pkg/grpc/proto/backend.proto). Translates `Predict` calls to HTTP requests against `hailo-vision-http`.

**Environment variables:**

| Variable | Default | Description |
|---|---|---|
| `HAILO_HTTP_BASE` | `http://127.0.0.1:8080` | URL of the HTTP service |
| `GRPC_MAX_WORKERS` | `4` | gRPC thread pool size |

---

## File overview

```
hailo-localai/
├── Dockerfile              # HTTP service (Raspbian packages + Hailo SDK)
├── Dockerfile.grpc         # gRPC bridge (python:3.13-slim + grpcio)
├── docker-compose.yml      # Stack definition
├── hailo_vision_service.py # Flask HTTP service with YOLOv8s inference
├── hailo_grpc_backend.py   # LocalAI gRPC backend bridge
├── backend_pb2.py          # Generated proto stubs (LocalAI backend.proto)
├── backend_pb2_grpc.py     # Generated proto stubs (LocalAI backend.proto)
├── hailo-vision-v1.yaml    # LocalAI model config
└── raspberrypi-archive-keyring.pgp  # Raspbian repo keyring for Docker build
```

---

## Notes

- Only one process can open `/dev/hailo0` at a time. If the container fails to start with `HAILO_OUT_OF_PHYSICAL_DEVICES`, make sure no other process is using the device.
- The Hailo device initialisation takes ~30 s on first load; the healthcheck has a `start_period: 60s` to account for this.
- Proto stubs (`backend_pb2*.py`) were generated from [LocalAI master branch `backend.proto`](https://github.com/mudler/LocalAI/blob/master/pkg/grpc/proto/backend.proto). Regenerate with `python -m grpc_tools.protoc` if the proto changes.

---

## License

MIT
