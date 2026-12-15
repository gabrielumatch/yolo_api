# YOLO Object Detection API

A small Flask service that runs a pretrained YOLOv8 model on uploaded images and returns the detected objects as JSON, with a browser page for trying it out.

## Why

Pretrained detectors are easy to run in a notebook and less easy to call from other software. This project wraps Ultralytics YOLOv8 behind two HTTP endpoints and a one-page web UI, packaged with a Dockerfile and a pytest suite, so detection can be used as a plain web service.

## What it does

- Accepts an image upload (`png`, `jpg`, `jpeg` or `gif` extension, up to 16 MB) as `multipart/form-data`. I've used it with PNG and JPEG; GIFs pass the extension check but are untested.
- Runs YOLOv8n (nano, the 80 COCO classes) with a confidence threshold of 0.25.
- Returns each detection's class name, confidence and bounding box (`[x1, y1, x2, y2]` in pixels of the original image).
- Draws labelled green boxes on the image with OpenCV and saves the annotated copy.
- Serves a Bootstrap page at `/` that uploads an image, shows the annotated result and lists each detection with its confidence.
- Uses the GPU when PyTorch sees CUDA, otherwise the CPU.

## Examples

Results from the web interface:

**A single person**

![Person detected in a street photo](assets/1.png)

**Several objects (person and skateboard)**

![Person and skateboard detected](assets/2.png)

## How it works

```mermaid
flowchart LR
    C[Browser or HTTP client] -- multipart 'file' --> F[Flask route]
    F -- extension check, secure_filename --> S[(app/static/uploads)]
    F --> D[YOLODetector.detect]
    D -- YOLOv8n inference --> D
    D -- OpenCV boxes + labels --> S
    D -- class, confidence, bbox --> F
    F -- JSON --> C
```

1. The route checks that a `file` field exists, is not empty and has an allowed extension. Flask rejects bodies over 16 MB with `413`.
2. The file is saved as `app/static/uploads/<unix time>_<filename>` (sanitised with `secure_filename`).
3. `YOLODetector` (`app/utils/yolo_detector.py`) loads the model once at startup, runs inference on the saved file, draws the boxes over it in place and returns a list of detections.
4. `/detect` returns the detections plus a URL to the annotated image (used by the web page); `/api/detect` returns the detections only.

Layout:

```
app.py                      entry point: Flask app, routes, detector instance
app/__init__.py             create_app() factory with env-based config (used by the tests)
app/config.py               Development / Production / Testing config classes
app/utils/yolo_detector.py  YOLOv8 wrapper: inference + OpenCV annotation
app/templates/index.html    upload page (Bootstrap 5, vanilla JS)
tests/                      pytest suite (API and detector)
```

`app.py` sets its settings directly in code (model `yolov8n.pt`, confidence 0.25, 16 MB limit, upload folder `app/static/uploads`). The `create_app()` factory in `app/__init__.py` reads `YOLO_MODEL`, `YOLO_CONF`, `UPLOAD_FOLDER` and `MAX_CONTENT_LENGTH` from the environment or a `.env` file, but it is only used by the test suite at the moment. Running `python app.py` (directly or in Docker) ignores those variables.

## API reference

| Method | Path | Input | Success response (200) |
|---|---|---|---|
| `GET` | `/` | none | HTML upload page |
| `POST` | `/api/detect` | `multipart/form-data` with an image in field `file` | `{"success": true, "detections": [Detection, ...]}` |
| `POST` | `/detect` | `multipart/form-data` with an image in field `file` | `{"success": true, "result_image": "/static/uploads/<name>", "detections": [Detection, ...]}` |

`Detection` is:

```json
{ "class": "person", "confidence": 0.9255, "bbox": [412.0, 318.0, 598.0, 655.0] }
```

Errors:

| Status | Body | When |
|---|---|---|
| `400` | `{"error": "No file part"}` | no `file` field in the form |
| `400` | `{"error": "No selected file"}` | `file` present but with an empty filename |
| `400` | `{"error": "File type not allowed"}` | extension not in `png`, `jpg`, `jpeg`, `gif` |
| `413` | Flask's HTML error page | request body over 16 MB |

Example:

```bash
curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/api/detect
```

Both endpoints keep the uploaded (annotated) image on disk; nothing cleans the upload folder up.

## Tech stack

- Python 3.10, Flask 3.0
- Ultralytics 8.0.196 (YOLOv8), PyTorch, OpenCV (installed with Ultralytics), NumPy
- Bootstrap 5 and vanilla JavaScript for the web page
- pytest, pytest-mock, pytest-cov
- Docker (`pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime` base image) and Docker Compose

## Getting started

### Local

Requires Python 3.10 (the pinned NumPy 1.24.3 does not install on 3.12+).

`requirements.txt` does not pin PyTorch. Install a 2.x version below 2.6 before the rest: from 2.6, `torch.load` defaults to `weights_only=True`, and the pinned Ultralytics 8.0.196 calls it without `weights_only=False`, so loading `yolov8n.pt` fails.

```bash
git clone https://github.com/gabrielumatch/yolo_api.git
cd yolo_api

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install PyTorch 2.1 first (the version in the Docker image).
# CPU / default build:
pip install torch==2.1.2 torchvision==0.16.2
# or, for an NVIDIA GPU:
# pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. On first start Ultralytics downloads the `yolov8n.pt` weights (about 6 MB); `*.pt` files are gitignored. `app.py` starts Flask's development server with `debug=True` on `0.0.0.0:5000`.

### Docker

```bash
docker compose up --build
```

`docker-compose.yml` maps port 5000, mounts `./app/static/uploads` and reserves one NVIDIA GPU, so it needs the NVIDIA Container Toolkit. On a machine without a GPU, build and run the image directly; the detector falls back to the CPU:

```bash
docker build -t yolo_api .
docker run -p 5000:5000 yolo_api
```

The container runs `python app.py`, so it also uses the Flask development server. The `YOLO_MODEL`, `YOLO_CONF` and `MAX_CONTENT_LENGTH` variables in the Compose file are not read by `app.py` (see "How it works").

### Tests

```bash
pytest                    # all tests, with a coverage report (term + htmlcov/)
pytest -m unit            # detector tests
pytest -m integration     # API tests
pytest -m "not slow"      # skip the test that runs real inference
```

The API tests mock `YOLODetector.detect`, so they check request validation and response shape rather than detection quality. The app fixture still loads the YOLOv8n weights, so the first run needs network access to download them.

## Changing the model or threshold

`YOLODetector` takes any Ultralytics weights name (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`; larger is slower and more accurate) and `detect()` takes a `conf` threshold from 0 to 1. With `app.py`, change them in code:

```python
detector = YOLODetector("yolov8s.pt")        # app.py
results = detector.detect(filepath, conf=0.4)
```

## Troubleshooting

- **CUDA not used:** check `python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False`, install a CUDA build of PyTorch that matches your driver.
- **Out of memory:** use a smaller model or smaller images.
- **Upload rejected:** files must be under 16 MB with an allowed extension.
- **`_pickle.UnpicklingError` / `weights_only` error when loading the model:** PyTorch is 2.6 or newer; install `torch==2.1.2` as shown above.
- **Port 5000 already in use on macOS:** AirPlay Receiver listens on 5000. Turn it off in System Settings or change the port in `app.run(...)`.
- **`docker compose up` fails with a GPU/driver error:** install the NVIDIA Container Toolkit, or use the plain `docker run` command above.

## Known limitations

- `app.py` duplicates the routes in `create_app()` and ignores the environment-based config; the two should be merged.
- Debug mode is always on and there is no production WSGI server configured (`gunicorn` is in the requirements but not used).
- Uploaded images accumulate in `app/static/uploads`.
