"""Hugging Face Gradio Space (ZeroGPU-compatible) + Mounted FastAPI REST API.

Lets Gradio manage server binding natively (avoiding ZeroGPU port 7860 conflicts)
while attaching custom FastAPI endpoints with guaranteed Open CORS (*):
- `/`              : Interactive Gradio UI (annotated image + SKU/Amount table)
- `/health`        : Readiness check
- `/predict`       : POST multipart image -> JSON {total_items, items, annotated_image_base64, ...}
- `/predict/image` : POST multipart image -> raw annotated JPEG + count headers
"""

from __future__ import annotations

try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

    spaces = _DummySpaces()

import io
import os
import threading
from pathlib import Path

import gradio as gr
from PIL import Image

from service.api import api_router, load_detector


@spaces.GPU
def ui_detect(image_path: str | None, conf: float):
    if not image_path:
        return None, [], {"error": "Please upload an image first."}

    det = load_detector()
    raw_bytes = Path(image_path).read_bytes()
    payload, jpeg_bytes = det.predict(raw_bytes, conf_threshold=float(conf))

    annotated_img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    table_rows = [[r["sku"], r["display_name"], r["amount"]] for r in payload["items"]]
    summary_json = {
        "total_items": payload["total_items"],
        "items": payload["items"],
        "meta": payload["meta"],
    }
    return annotated_img, table_rows, summary_json


with gr.Blocks(title="Warung SKU Detector & Counter") as demo:
    gr.Markdown(
        "# Warung SKU Detector & Counter\n"
        "Upload a product or bundle photo to detect and count SKUs. "
        "REST API endpoints (HTTPS + Open CORS `*`): `POST /predict`, `POST /predict/image`, `GET /health`."
    )
    with gr.Row():
        with gr.Column():
            inp_img = gr.Image(type="filepath", label="Upload Product / Bundle Photo")
            conf_slider = gr.Slider(
                minimum=0.10,
                maximum=0.95,
                value=0.60,
                step=0.05,
                label="Confidence Threshold",
            )
            run_btn = gr.Button("Detect & Count", variant="primary")
        with gr.Column():
            out_img = gr.Image(type="pil", label="Annotated Output (Bounding Boxes)")
            out_table = gr.Dataframe(
                headers=["SKU", "Product Name", "Amount"],
                datatype=["str", "str", "number"],
                label="Detected SKUs",
            )
            out_json = gr.JSON(label="API Summary Payload")

    run_btn.click(
        fn=ui_detect,
        inputs=[inp_img, conf_slider],
        outputs=[out_img, out_table, out_json],
    )


if __name__ == "__main__":
    load_detector()
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or "7860")
    # Disable Node.js SSR proxy so FastAPI directly owns 0.0.0.0:7860 for /health & /predict
    _, local_url, _ = demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        ssr_mode=False,
        prevent_thread_lock=True,
    )
    # Attach our FastAPI endpoints (/health, /predict, /predict/image + Open CORS *)
    demo.app.include_router(api_router)
    print(f"[startup] Gradio + FastAPI routes live at {local_url} (/health, /predict, /predict/image)")
    # Block main thread cleanly (Gradio 6 block_thread() can return immediately)
    threading.Event().wait()
