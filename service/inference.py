"""Lightweight ONNX Runtime YOLOv11 inference, preprocessing, and visualization engine.

Handles smartphone/web photo decoding (JPEG, PNG, WebP, iPhone HEIC/HEIF),
EXIF orientation correction, aspect-preserving 640x640 letterboxing, ONNX
inference, per-class + cross-class duplicate NMS, crisp bounding-box drawing,
and tabular per-SKU counting.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False


# Exact 8-class mapping matching data/yolo_dataset/data.yaml
SKU_CLASSES: list[str] = [
    "aqua_botol_600ml",
    "bear_brand_susu_steril_189ml",
    "indomie_mi_goreng_85g",
    "indomie_rasa_soto_mie_70g",
    "le_minerale_botol_600ml",
    "mie_sedaap_goreng_90g",
    "teh_pucuk_harum_350ml",
    "ultra_milk_uht_cokelat_200ml",
]

SKU_DISPLAY_NAMES: dict[str, str] = {
    "aqua_botol_600ml": "Aqua Botol 600ml",
    "bear_brand_susu_steril_189ml": "Bear Brand Susu Steril 189ml",
    "indomie_mi_goreng_85g": "Indomie Mi Goreng 85g",
    "indomie_rasa_soto_mie_70g": "Indomie Rasa Soto Mie 70g",
    "le_minerale_botol_600ml": "Le Minerale Botol 600ml",
    "mie_sedaap_goreng_90g": "Mie Sedaap Goreng 90g",
    "teh_pucuk_harum_350ml": "Teh Pucuk Harum 350ml",
    "ultra_milk_uht_cokelat_200ml": "Ultra Milk UHT Cokelat 200ml",
}

# Distinct high-contrast BGR colors for OpenCV drawing (one per class)
CLASS_COLORS_BGR: list[tuple[int, int, int]] = [
    (230, 139, 34),   # 0: Blue (Aqua)
    (82, 82, 250),    # 1: Red (Bear Brand)
    (87, 192, 64),    # 2: Green (Indomie Goreng)
    (20, 126, 253),   # 3: Orange (Indomie Soto)
    (219, 75, 190),   # 4: Violet (Le Minerale)
    (191, 170, 21),   # 5: Cyan (Mie Sedaap)
    (5, 176, 250),    # 6: Amber (Teh Pucuk)
    (128, 73, 230),   # 7: Pink (Ultra Milk)
]


@dataclass
class Detection:
    class_id: int
    sku: str
    display_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


def decode_uploaded_image(image_bytes: bytes, max_output_dim: int = 1280) -> np.ndarray:
    """Decode raw uploaded bytes (JPG/PNG/WebP/HEIC), apply EXIF transpose, return RGB uint8."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                im = im.convert("RGB")

            if max_output_dim > 0 and max(im.size) > max_output_dim:
                im.thumbnail((max_output_dim, max_output_dim), Image.Resampling.LANCZOS)

            return np.asarray(im, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc


def letterbox_rgb(
    img_rgb: np.ndarray,
    new_shape: int = 640,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize RGB image with preserved aspect ratio + YOLO padding to (new_shape, new_shape)."""
    h, w = img_rgb.shape[:2]
    ratio = min(new_shape / float(h), new_shape / float(w))
    new_w = int(round(w * ratio))
    new_h = int(round(h * ratio))

    dw = (new_shape - new_w) / 2.0
    dh = (new_shape - new_h) / 2.0

    interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )
    return padded, ratio, (left, top)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class WarungONNXDetector:
    """Production YOLOv11s ONNX Runtime detector & SKU counter."""

    def __init__(
        self,
        model_path: Path,
        class_names: list[str] | None = None,
        img_size: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.model_path}")

        self.class_names = class_names or list(SKU_CLASSES)
        self.img_size = img_size

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep memory footprint lean for 512 MB free-tier containers (e.g. Render Free)
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self._lock = threading.Lock()

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        # Prefer CPU cleanly if CUDA DLLs are not present on cloud CPU hosts
        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=sess_opts, providers=providers
            )
        except Exception:
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

        self.active_providers = self.session.get_providers()
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        # Auto-read square input size if static in ONNX graph
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
            self.img_size = int(inp.shape[2])

    def _preprocess(self, img_rgb: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        padded, ratio, pad = letterbox_rgb(img_rgb, new_shape=self.img_size)
        tensor = padded.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))  # HWC -> CHW
        tensor = np.expand_dims(tensor, axis=0)   # NCHW (1, 3, H, W)
        return np.ascontiguousarray(tensor), ratio, pad

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_w: int,
        orig_h: int,
        ratio: float,
        pad: tuple[float, float],
        conf_threshold: float,
        iou_threshold: float,
        cross_class_iou: float = 0.65,
    ) -> list[Detection]:
        """Decode Ultralytics YOLOv11 ONNX output (1, 4+nc, 8400) into final Detections."""
        preds = np.squeeze(raw_output, axis=0)
        nc = len(self.class_names)
        # Expected shape (4 + nc, N); transpose if exported as (N, 4 + nc)
        if preds.ndim != 2:
            raise RuntimeError(f"Unexpected ONNX output shape: {raw_output.shape}")
        if preds.shape[0] == 4 + nc:
            preds = preds.T  # -> (N, 4 + nc)
        elif preds.shape[1] != 4 + nc:
            raise RuntimeError(
                f"ONNX output shape {raw_output.shape} does not match {nc} classes (expected 4+{nc}={4+nc})."
            )

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        keep = confidences >= conf_threshold
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]

        # Convert center xywh -> xyxy in letterbox space, then map back to original image space
        pad_x, pad_y = pad
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_x) / ratio
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_y) / ratio
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_x) / ratio
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_y) / ratio

        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        # Per-class NMS first
        per_class_kept: list[Detection] = []
        for cid in np.unique(class_ids):
            idxs = np.where(class_ids == cid)[0]
            nms_boxes = [
                [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
                for i in idxs
            ]
            nms_scores = [float(confidences[i]) for i in idxs]
            kept_local = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, conf_threshold, iou_threshold)
            if len(kept_local) == 0:
                continue
            for k in np.asarray(kept_local).reshape(-1):
                orig_i = int(idxs[int(k)])
                sku = self.class_names[int(cid)]
                per_class_kept.append(
                    Detection(
                        class_id=int(cid),
                        sku=sku,
                        display_name=SKU_DISPLAY_NAMES.get(sku, sku),
                        confidence=float(confidences[orig_i]),
                        bbox_xyxy=(
                            float(x1[orig_i]),
                            float(y1[orig_i]),
                            float(x2[orig_i]),
                            float(y2[orig_i]),
                        ),
                    )
                )

        # Cross-class duplicate suppression: prevent counting one physical item as two SKUs
        per_class_kept.sort(key=lambda d: d.confidence, reverse=True)
        final_dets: list[Detection] = []
        for det in per_class_kept:
            if any(_box_iou(det.bbox_xyxy, kept.bbox_xyxy) > cross_class_iou for kept in final_dets):
                continue
            final_dets.append(det)

        return final_dets

    def draw_annotations(self, img_rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Render clean, resolution-adaptive bounding boxes and labels onto a copy of img_rgb."""
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale_ref = max(h, w) / 640.0
        thickness = max(2, int(round(2.2 * scale_ref)))
        font_scale = max(0.38, 0.44 * scale_ref)
        font_thick = max(1, int(round(1.2 * scale_ref)))
        font = cv2.FONT_HERSHEY_SIMPLEX

        for det in detections:
            color = CLASS_COLORS_BGR[det.class_id % len(CLASS_COLORS_BGR)]
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

            label = f"{det.display_name} {det.confidence * 100:.0f}%"
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)
            pad_x, pad_y = 6, 4
            pill_h = th + baseline + 2 * pad_y
            pill_y1 = y1 - pill_h if y1 - pill_h >= 0 else min(h - pill_h, y1)
            pill_y2 = pill_y1 + pill_h
            pill_x2 = min(w, x1 + tw + 2 * pad_x)

            cv2.rectangle(bgr, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
            cv2.putText(
                bgr,
                label,
                (x1 + pad_x, pill_y2 - baseline - pad_y),
                font,
                font_scale,
                (255, 255, 255),
                font_thick,
                lineType=cv2.LINE_AA,
            )

        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def predict(
        self,
        image_bytes: bytes,
        conf_threshold: float = 0.60,
        iou_threshold: float = 0.45,
        max_output_dim: int = 1280,
        jpeg_quality: int = 90,
    ) -> tuple[dict[str, Any], bytes]:
        """Run full preprocessing -> ONNX inference -> NMS -> rendering -> tabular count summary."""
        t0 = time.perf_counter()
        img_rgb = decode_uploaded_image(image_bytes, max_output_dim=max_output_dim)
        orig_h, orig_w = img_rgb.shape[:2]

        inp_tensor, ratio, pad = self._preprocess(img_rgb)
        with self._lock:
            raw_out = self.session.run([self.output_name], {self.input_name: inp_tensor})[0]
        detections = self._postprocess(
            raw_out,
            orig_w=orig_w,
            orig_h=orig_h,
            ratio=ratio,
            pad=pad,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        annotated_rgb = self.draw_annotations(img_rgb, detections)
        out_buf = io.BytesIO()
        Image.fromarray(annotated_rgb).save(out_buf, format="JPEG", quality=jpeg_quality)
        annotated_jpeg = out_buf.getvalue()
        b64_img = "data:image/jpeg;base64," + base64.b64encode(annotated_jpeg).decode("ascii")

        # Build simple tabular data containing ONLY detected SKUs and their amounts
        counts = Counter(d.sku for d in detections)
        items_table = [
            {
                "sku": sku,
                "display_name": SKU_DISPLAY_NAMES.get(sku, sku),
                "amount": int(amount),
            }
            for sku, amount in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        payload: dict[str, Any] = {
            "total_items": int(sum(counts.values())),
            "items": items_table,
            "annotated_image_base64": b64_img,
            "detections": [
                {
                    "sku": d.sku,
                    "display_name": d.display_name,
                    "class_id": d.class_id,
                    "confidence": round(d.confidence, 4),
                    "bbox_xyxy": [round(v, 1) for v in d.bbox_xyxy],
                }
                for d in detections
            ],
            "meta": {
                "inference_ms": round(elapsed_ms, 1),
                "image_width": orig_w,
                "image_height": orig_h,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "provider": self.active_providers[0] if self.active_providers else "unknown",
            },
        }
        return payload, annotated_jpeg
