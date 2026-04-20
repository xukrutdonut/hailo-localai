#!/usr/bin/env python3
"""
LocalAI gRPC backend for Hailo-8L vision inference.

Implements LocalAI's backend.proto gRPC interface and translates
Predict() / PredictStream() calls to HTTP requests against the
Hailo vision HTTP service (hailo_vision_service.py).

Register with LocalAI via:
  --external-grpc-backends "hailo-vision-v1:192.168.0.80:50051"

Or in the Docker Swarm stack env:
  LOCALAI_EXTRA_BACKENDS=hailo-vision-v1:hailo-vision:50051
"""

import argparse
import base64
import json
import os
import signal
import sys
import time
import urllib.request
import urllib.error
from concurrent import futures

import grpc
import backend_pb2
import backend_pb2_grpc

HAILO_HTTP_BASE = os.environ.get("HAILO_HTTP_BASE", "http://127.0.0.1:8080")
MAX_WORKERS = int(os.environ.get("GRPC_MAX_WORKERS", "4"))
_ONE_DAY = 60 * 60 * 24


def _http_post(url: str, payload: dict, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read())


class HailoBackendServicer(backend_pb2_grpc.BackendServicer):
    """gRPC servicer that proxies requests to the Hailo HTTP vision service."""

    def Health(self, request, context):
        try:
            resp = urllib.request.urlopen(f"{HAILO_HTTP_BASE}/health", timeout=5)
            info = json.loads(resp.read())
            if info.get("hailo_ready"):
                return backend_pb2.Reply(message=b"OK")
        except Exception:
            pass
        context.set_code(grpc.StatusCode.UNAVAILABLE)
        context.set_details("Hailo HTTP service not reachable")
        return backend_pb2.Reply()

    def LoadModel(self, request, context):
        """
        LocalAI calls LoadModel before using the backend.
        We just verify the HTTP service is up – model is already loaded there.
        """
        try:
            resp = urllib.request.urlopen(f"{HAILO_HTTP_BASE}/health", timeout=10)
            info = json.loads(resp.read())
            if info.get("hailo_ready"):
                print(f"[hailo-grpc] Model ready: {info.get('model')}", flush=True)
                return backend_pb2.Result(success=True, message="Hailo model loaded")
        except Exception as exc:
            return backend_pb2.Result(success=False, message=str(exc))
        return backend_pb2.Result(success=False, message="Hailo not ready")

    def Status(self, request, context):
        try:
            resp = urllib.request.urlopen(f"{HAILO_HTTP_BASE}/health", timeout=5)
            info = json.loads(resp.read())
            if info.get("hailo_ready"):
                return backend_pb2.StatusResponse(
                    state=backend_pb2.StatusResponse.READY)
        except Exception:
            pass
        return backend_pb2.StatusResponse(
            state=backend_pb2.StatusResponse.UNINITIALIZED)

    def Predict(self, request, context):
        """
        Forward a vision chat request to the Hailo HTTP service.

        LocalAI passes the image as a data-URI in request.Images[0]
        and the text prompt in request.Prompt.
        """
        try:
            print(f"[hailo-grpc] Predict: images={len(request.Images)}"
                  f" messages={len(request.Messages)}"
                  f" prompt={repr(request.Prompt[:40]) if request.Prompt else '(empty)'}",
                  flush=True)

            messages = self._build_messages(request)
            result = _http_post(
                f"{HAILO_HTTP_BASE}/v1/chat/completions",
                {"model": "hailo-vision-v1", "messages": messages},
            )
            content = result["choices"][0]["message"]["content"]
            return backend_pb2.Reply(message=content.encode())
        except Exception as exc:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return backend_pb2.Reply()

    def PredictStream(self, request, context):
        """Streaming version – yield the full reply as a single chunk."""
        reply = self.Predict(request, context)
        yield reply

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_messages(request) -> list:
        """Convert a PredictOptions request into OpenAI messages list."""
        content = []

        # Text part (from Prompt or last Message)
        text = request.Prompt or ""
        if request.Messages:
            last = request.Messages[-1]
            if last.content:
                text = last.content

        if text:
            content.append({"type": "text", "text": text})

        # Image part (base64 data-URIs in request.Images)
        for img in request.Images:
            if img.startswith("data:"):
                url = img
            else:
                url = f"data:image/jpeg;base64,{img}"
            content.append({"type": "image_url", "image_url": {"url": url}})

        if not content:
            content.append({"type": "text", "text": "Describe this image."})

        return [{"role": "user", "content": content}]

    # ------------------------------------------------------------------
    # Unimplemented stubs (required by proto but not used for vision)
    # ------------------------------------------------------------------

    def Free(self, request, context):
        return backend_pb2.Result(success=True)

    def Embedding(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        return backend_pb2.EmbeddingResult()

    def GenerateImage(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        return backend_pb2.Result()

    def AudioTranscription(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        return backend_pb2.TranscriptResult()

    def TTS(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        return backend_pb2.Result()

    def TokenizeString(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        return backend_pb2.TokenizationResponse()

    def Detect(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        return backend_pb2.DetectResponse()


def serve(address: str):
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=MAX_WORKERS),
        options=[
            ("grpc.max_send_message_length", 50 * 1024 * 1024),
            ("grpc.max_receive_message_length", 50 * 1024 * 1024),
        ],
    )
    backend_pb2_grpc.add_BackendServicer_to_server(HailoBackendServicer(), server)
    server.add_insecure_port(address)
    server.start()
    print(f"[hailo-grpc] Listening on {address}  →  {HAILO_HTTP_BASE}", flush=True)

    def _shutdown(sig, frame):
        print("[hailo-grpc] Shutting down …", flush=True)
        server.stop(0)
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    while True:
        time.sleep(_ONE_DAY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hailo gRPC backend for LocalAI")
    parser.add_argument("--addr", default="0.0.0.0:50051",
                        help="gRPC listen address (default: 0.0.0.0:50051)")
    args = parser.parse_args()
    serve(args.addr)
