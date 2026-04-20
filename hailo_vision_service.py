#!/usr/bin/env python3
"""
LocalAI-compatible vision service backed by Hailo-8L hardware acceleration.

Exposes OpenAI-compatible endpoints:
  GET  /health               – liveness probe
  GET  /v1/models            – list available models
  POST /v1/chat/completions  – vision chat (image_url content type)
"""

import base64
import io
import json
import os
import time
import logging

import cv2
import numpy as np
from flask import Flask, request, jsonify
from PIL import Image

# Use the picamera2 Hailo wrapper – already installed on Raspberry Pi OS
# It handles device sharing, async inference and NMS output parsing.
from picamera2.devices.hailo.hailo import Hailo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COCO-80 class labels (yolov8s order)
# ---------------------------------------------------------------------------
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

HEF_PATH = os.environ.get("HAILO_HEF", "/usr/share/hailo-models/yolov8s_h8l.hef")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.45"))
INPUT_SIZE = 640


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def decode_image(url_or_b64: str) -> np.ndarray:
    """Accept data:image/...;base64,<data> or raw base64. Returns BGR ndarray."""
    if url_or_b64.startswith("data:"):
        _, encoded = url_or_b64.split(",", 1)
    else:
        encoded = url_or_b64
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def detections_to_objects(per_class: list, img_w: int, img_h: int,
                           threshold: float) -> list:
    """
    Convert Hailo NMS per-class output to a list of detection dicts.

    per_class: list of 80 arrays, each shaped (N, 5) = [y1, x1, y2, x2, score]
               coordinates are normalised 0-1 relative to the model input size.
    """
    objects = []
    for cls_id, dets in enumerate(per_class):
        for det in dets:
            y1, x1, y2, x2, score = det
            if score < threshold:
                continue
            objects.append({
                "class": COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id),
                "class_id": cls_id,
                "confidence": round(float(score), 4),
                "bbox": {
                    "x1": round(float(x1) * img_w),
                    "y1": round(float(y1) * img_h),
                    "x2": round(float(x2) * img_w),
                    "y2": round(float(y2) * img_h),
                },
            })
    objects.sort(key=lambda d: d["confidence"], reverse=True)
    return objects


def build_description(objects: list, img_w: int, img_h: int) -> str:
    """Generate a human-readable description of detected objects."""
    if not objects:
        return "No objects detected in the image."
    counts: dict = {}
    for obj in objects:
        counts[obj["class"]] = counts.get(obj["class"], 0) + 1
    summary = ", ".join(
        f"{n} {cls}" + ("s" if n > 1 else "") for cls, n in counts.items()
    )
    lines = [f"Detected: {summary}. Image size: {img_w}×{img_h} px.", ""]
    for obj in objects:
        b = obj["bbox"]
        lines.append(
            f"- {obj['class']} (confidence: {obj['confidence']:.0%})"
            f"  bbox=[{b['x1']},{b['y1']},{b['x2']},{b['y2']}]"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)

try:
    hailo = Hailo(HEF_PATH)
    input_shape = hailo.get_input_shape()  # (H, W, C)
    HAILO_READY = True
    log.info("Hailo ready. Model: %s  input: %s", os.path.basename(HEF_PATH), input_shape)
except Exception as exc:
    log.error("Failed to initialise Hailo: %s", exc)
    hailo = None
    input_shape = (INPUT_SIZE, INPUT_SIZE, 3)
    HAILO_READY = False


def run_inference(bgr_image: np.ndarray) -> list:
    """Resize image to model input size and run Hailo inference."""
    h, w = input_shape[:2]
    resized = cv2.resize(bgr_image, (w, h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return hailo.run(rgb)


@app.route("/health", methods=["GET"])
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "service": "hailo-vision-service",
        "status": "healthy" if HAILO_READY else "degraded",
        "hailo_ready": HAILO_READY,
        "model": os.path.basename(HEF_PATH),
        "input_shape": list(input_shape),
        "version": "2.0.0",
    })


@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "object": "list",
        "data": [{
            "id": "hailo-vision-v1",
            "object": "model",
            "created": 1700000000,
            "owned_by": "hailo",
        }],
    })


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    if not HAILO_READY:
        return jsonify({"error": "Hailo device not available"}), 503

    data = request.get_json(force=True)
    messages = data.get("messages", [])

    image_bgr = None
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                try:
                    image_bgr = decode_image(part["image_url"]["url"])
                except Exception as exc:
                    return jsonify({"error": f"Failed to decode image: {exc}"}), 400
                break
        if image_bgr is not None:
            break

    if image_bgr is None:
        return jsonify({"error": "No image_url found in messages"}), 400

    img_h, img_w = image_bgr.shape[:2]

    t0 = time.monotonic()
    per_class = run_inference(image_bgr)
    elapsed_ms = (time.monotonic() - t0) * 1000

    objects = detections_to_objects(per_class, img_w, img_h, CONFIDENCE_THRESHOLD)
    description = build_description(objects, img_w, img_h)

    payload = {
        "detections": objects,
        "image_size": {"width": img_w, "height": img_h},
        "inference_ms": round(elapsed_ms, 1),
        "model": os.path.basename(HEF_PATH),
        "description": description,
    }

    return jsonify({
        "id": f"chatcmpl-hailo-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "hailo-vision-v1",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": description,
                "hailo_data": payload,
            },
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })


if __name__ == "__main__":
    log.info("🚀 Starting Hailo Vision Service on :8080")
    app.run(host="0.0.0.0", port=8080, debug=False)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COCO-80 class labels (yolov8s order)
# ---------------------------------------------------------------------------
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

HEF_PATH = os.environ.get("HAILO_HEF", "/usr/share/hailo-models/yolov8s_h8l.hef")
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.45"))
INPUT_SIZE = 640


# ---------------------------------------------------------------------------
# Hailo inference wrapper (adapted from picamera2 reference implementation)
# ---------------------------------------------------------------------------
class HailoDetector:
    _vdevice = None
    _ref_count = 0

    def __init__(self, hef_path: str):
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN

        self.hef_path = hef_path
        self.hef = HEF(hef_path)

        if HailoDetector._vdevice is None:
            HailoDetector._vdevice = VDevice(params)
        HailoDetector._ref_count += 1
        self.target = HailoDetector._vdevice

        self.infer_model = self.target.create_infer_model(hef_path)
        self.infer_model.set_batch_size(1)

        # Use native input format; float32 output for easy NMS parsing
        input_fmt = self.hef.get_input_vstream_infos()[0].format.type
        self.infer_model.input().set_format_type(input_fmt)
        for output in self.infer_model.outputs:
            output.set_format_type(FormatType.FLOAT32)

        self.num_outputs = len(self.infer_model.outputs)
        self.configured = self.infer_model.configure()
        log.info("Hailo model loaded: %s", hef_path)

    # --- internal async machinery ---

    def _callback(self, completion_info, bindings, future: Future):
        if getattr(future, "_error", False):
            return
        if completion_info.exception:
            future._error = True
            future.set_exception(completion_info.exception)
        else:
            if self.num_outputs == 1:
                future.set_result(bindings.output().get_buffer())
            else:
                result = {n: bindings.output(n).get_buffer()
                          for n in bindings._output_names}
                future.set_result(result)

    def _make_bindings(self):
        output_buffers = {
            name: np.empty(self.infer_model.output(name).shape, dtype=np.float32)
            for name in self.infer_model.output_names
        }
        return self.configured.create_bindings(output_buffers=output_buffers)

    def run(self, frame: np.ndarray) -> list:
        """
        Run inference on a single BGR or RGB frame (any size).
        Returns a list of 80 arrays shaped (N, 5) = [y1,x1,y2,x2,score] (0-1 normalised).
        """
        # Resize to model input size
        resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
        if resized.dtype != np.uint8:
            resized = resized.astype(np.uint8)

        future = Future()
        future._error = False
        bindings = self._make_bindings()
        bindings.input().set_buffer(np.expand_dims(resized, axis=0))

        self.configured.wait_for_async_ready(timeout_ms=10000)
        self.configured.run_async(
            [bindings],
            partial(self._callback, bindings=bindings, future=future),
        )
        raw = future.result()  # flat float32 array of shape [40080]

        return self._parse_nms(raw)

    @staticmethod
    def _parse_nms(raw: np.ndarray) -> list:
        """
        Parse Hailo NMS flat buffer into per-class detection lists.
        Layout: for each of 80 classes → 1 float count + 100 * 5 floats detections.
        Each detection: [y1, x1, y2, x2, score] normalised 0-1.
        """
        num_classes = 80
        max_proposals = 100
        stride = 1 + max_proposals * 5  # 501

        results = []
        for cls_id in range(num_classes):
            offset = cls_id * stride
            count = int(raw[offset])
            if count == 0:
                results.append(np.empty((0, 5), dtype=np.float64))
                continue
            dets = raw[offset + 1: offset + 1 + count * 5].reshape(count, 5)
            results.append(dets)
        return results

    def close(self):
        del self.configured
        HailoDetector._ref_count -= 1
        if HailoDetector._ref_count == 0:
            self.target.release()
            HailoDetector._vdevice = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def decode_image(url_or_b64: str) -> np.ndarray:
    """Accept data:image/...;base64,<data> or raw base64, return BGR ndarray."""
    if url_or_b64.startswith("data:"):
        _, encoded = url_or_b64.split(",", 1)
    else:
        encoded = url_or_b64
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def detections_to_objects(per_class: list, img_w: int, img_h: int,
                           threshold: float) -> list:
    """Convert per-class NMS arrays to a clean list of detection dicts."""
    objects = []
    for cls_id, dets in enumerate(per_class):
        for det in dets:
            y1, x1, y2, x2, score = det
            if score < threshold:
                continue
            objects.append({
                "class": COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id),
                "class_id": cls_id,
                "confidence": round(float(score), 4),
                "bbox": {
                    "x1": round(float(x1) * img_w),
                    "y1": round(float(y1) * img_h),
                    "x2": round(float(x2) * img_w),
                    "y2": round(float(y2) * img_h),
                },
            })
    objects.sort(key=lambda d: d["confidence"], reverse=True)
    return objects


def build_description(objects: list, img_w: int, img_h: int) -> str:
    """Generate a human-readable description of detected objects."""
    if not objects:
        return "No objects detected in the image."
    counts: dict[str, int] = {}
    for obj in objects:
        counts[obj["class"]] = counts.get(obj["class"], 0) + 1
    summary = ", ".join(
        f"{n} {cls}" + ("s" if n > 1 else "") for cls, n in counts.items()
    )
    lines = [f"Detected: {summary}. Image size: {img_w}×{img_h} px.", ""]
    for obj in objects:
        b = obj["bbox"]
        lines.append(
            f"- {obj['class']} (confidence: {obj['confidence']:.0%})"
            f"  bbox=[{b['x1']},{b['y1']},{b['x2']},{b['y2']}]"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)

try:
    detector = HailoDetector(HEF_PATH)
    HAILO_READY = True
except Exception as exc:
    log.error("Failed to initialise Hailo detector: %s", exc)
    detector = None
    HAILO_READY = False


@app.route("/health", methods=["GET"])
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "service": "hailo-vision-service",
        "status": "healthy" if HAILO_READY else "degraded",
        "hailo_ready": HAILO_READY,
        "model": os.path.basename(HEF_PATH),
        "version": "2.0.0",
    })


@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "object": "list",
        "data": [{
            "id": "hailo-vision-v1",
            "object": "model",
            "created": 1700000000,
            "owned_by": "hailo",
        }],
    })


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    if not HAILO_READY:
        return jsonify({"error": "Hailo device not available"}), 503

    data = request.get_json(force=True)
    messages = data.get("messages", [])

    image_bgr = None
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                try:
                    image_bgr = decode_image(part["image_url"]["url"])
                except Exception as exc:
                    return jsonify({"error": f"Failed to decode image: {exc}"}), 400
                break
        if image_bgr is not None:
            break

    if image_bgr is None:
        return jsonify({"error": "No image_url found in messages"}), 400

    img_h, img_w = image_bgr.shape[:2]

    t0 = time.monotonic()
    per_class = detector.run(image_bgr)
    elapsed_ms = (time.monotonic() - t0) * 1000

    objects = detections_to_objects(per_class, img_w, img_h, CONFIDENCE_THRESHOLD)
    description = build_description(objects, img_w, img_h)

    payload = {
        "detections": objects,
        "image_size": {"width": img_w, "height": img_h},
        "inference_ms": round(elapsed_ms, 1),
        "model": os.path.basename(HEF_PATH),
        "description": description,
    }

    return jsonify({
        "id": f"chatcmpl-hailo-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "hailo-vision-v1",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": description,
                # full structured data in a custom field
                "hailo_data": payload,
            },
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    })


if __name__ == "__main__":
    log.info("🚀 Starting Hailo Vision Service on :8080")
    app.run(host="0.0.0.0", port=8080, debug=False)
