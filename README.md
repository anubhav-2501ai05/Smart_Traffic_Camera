# Smart Traffic Camera

Real-time traffic monitoring system built with YOLOv8, ByteTrack, Lucas–Kanade optical flow, and GPU-accelerated license plate OCR. It tracks vehicles across video/camera streams, checks motorcycle riders for helmet violations, detects and tracks license plates at native resolution, reads plate text asynchronously, and logs every vehicle to a CSV sheet.

Tested on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** at **23.8 FPS average** across all four models running together.

---

## Demo

![Smart Traffic Camera Demo](demo/demo_preview.gif)

- Full annotated output video (20.8 s, H.264): [`demo/demo_output.mp4`](demo/demo_output.mp4)
- **Red box (`NO HELMET`)**: Confirmed two-wheeler helmet violation (`2+` detections)
- **Blue/cyan plate box**: Optical-flow-tracked license plate refreshed every 12 frames

---

## What It Does

1. **Vehicle Detection & Tracking** — Detects bicycles, cars, motorcycles, buses, and trucks with `yolov8s.pt` + ByteTrack (`persist=True`) and assigns each vehicle a persistent `vehicle_id`.
2. **Helmet Violation Detection (Two-Wheelers)** — Runs a custom-trained YOLOv8n helmet model on padded motorcycle crops (expanded upward to keep the rider's head in frame). Requires `2` separate `no_helmet` hits (`conf >= 0.5`) before marking a rider as a violator to avoid single-frame false alarms.
3. **Selective Plate Detection** — For motorcycles, plate search only starts once a `no_helmet` violation is confirmed. For cars, buses, and trucks, plate detection runs once the vehicle enters the lower half of the frame (`cy > 300`).
4. **Optical-Flow Plate Box Tracking** — Instead of tying the plate box rigidly to the vehicle box, a `5 × 3` grid (15 points) inside each detected plate is tracked frame-to-frame with `cv2.calcOpticalFlowPyrLK` + RANSAC `estimateAffinePartial2D`, then snapped back by the plate detector every 12 frames.
5. **Asynchronous OCR & Logging** — Plate reading (`fast-plate-ocr`) runs in a dedicated background thread via `queue.Queue` so OCR never drops the video FPS. Each vehicle is logged when it exits the frame (`LOST_FRAMES = 30`), with automatic retry/backup handling if `vehicle_log.csv` is open in Excel.

---

## Pipeline Overview

```
Video Frame (orig)
  │
  ├──► Resize to 1020×500 (detection frame)
  │       │
  │       ├─► Grayscale LK Optical Flow (track_plates) ──► updates active plate boxes
  │       │
  │       └─► YOLOv8s + ByteTrack (classes [1,2,3,5,7], imgsz=640, conf=0.15)
  │               │
  │               ▼  per tracked vehicle (staggered via turn = obj_id + count)
  │       ┌───────┴────────────────────────────────────────┐
  │       │                                                │
  │       ▼ (motorcycle, every 5 frames)                   ▼ (plate search / 12-frame refresh)
  │   Helmet YOLOv8n (imgsz=320, conf=0.5)            Map box back to orig via (sx, sy)
  │   2 hits of 'no_helmet' -> violator = True             │
  │                                                        ▼
  │                                               Plate YOLOv8n (imgsz=320, conf=0.1)
  │                                               Check center inside vehicle box & conf > 0.5
  │                                               Save highest-conf crop (stop at conf >= 0.7)
  │
  └──► On vehicle exit (missing > 30 frames & lifetime >= 15 frames)
          └─► Push job to ocr_queue ──► Background Thread: fast-plate-ocr (CUDA)
                                           └─► Regex check -> vehicle_log.csv
```

### Design Choices That Keep FPS High

- **Two-resolution strategy**: Tracking, helmet checks, and optical flow run on a downscaled `1020 × 500` frame, while `crop_orig()` maps coordinates back using `(orig_w / W, orig_h / H)` so the plate detector and OCR get full-resolution crops.
- **Staggered scheduling**: Using `turn = obj_id + count`, helmet detection runs once every `5` frames per bike (`HELMET_EVERY = 5`), plate search runs every `3` frames (`PLATE_EVERY = 3`), and plate box snapping runs every `12` frames (`REFRESH_EVERY = 12`), spreading GPU load across frames instead of spiking on a single frame.
- **Stop-on-good-crop**: Once a vehicle's saved plate crop reaches `conf >= 0.70`, repeated plate searches stop for that vehicle and only lightweight optical flow + 12-frame refreshes remain.
- **Fallback evidence capture**: If a `no_helmet` motorcycle leaves without a readable plate detected, a full padded crop of the rider and bike is saved as `violation_image` in `saved_plates/`.

---

## Submodels & Training Details

| Component | Model / Checkpoint | Dataset / Source | Input Size | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| Vehicle Tracker | `yolov8s.pt` + ByteTrack | Pretrained COCO (classes `1, 2, 3, 5, 7`) | `640` | Detect & track `bicycle`, `car`, `motorcycle`, `bus`, `truck` |
| Helmet Detector | `runs/detect/train-6/weights/best.pt` (YOLOv8n, 3.13M params) | Merged Roboflow datasets (`merged_helmet_dataset`: `1,430` train / `205` valid) | `320` (infer) / `640` (train) | Classify rider `helmet` vs `no_helmet` |
| Plate Detector | `License-Plate-Recognition-13/best.pt` (YOLOv8n, 3.13M params) | Roboflow `license-plate-recognition-rxg4e` v13 (`98,798` train / `2,048` valid / `1,020` test) | `320` (infer) | Single-class `License_Plate` localization |
| Plate OCR | `fast-plate-ocr` (`cct-s-v2-global-model`, CUDA) | Pretrained global plate OCR | Plate crop | Read alphanumeric plate text & match Indian format `^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$` |

### 1. Helmet Detection Submodel (`Helmet_Detection.ipynb`)

- Merged two Roboflow datasets (`helmet-motorcycle--3` and `Motorcycle-helmet-1`) with a unified class mapping (`0: helmet`, `1: no_helmet`), producing `1,430` training images and `205` validation images.
- Trained `yolov8n.pt` for `35` epochs (`imgsz=640`, `batch=16`, `lr0=0.01`, `device=0`) in `runs/detect/train-6`.

### 2. Number Plate Detection Submodel (`Number_plate_Detection.ipynb`)

- Built around Roboflow's `license-plate-recognition-rxg4e` (v13, single class `License_Plate`, 101,866 total images with orientation/crop/rotation/blur augmentations).
- Uses the trained YOLOv8n weights (`License-Plate-Recognition-13/best.pt`, `8.6 GFLOPs`).

---

## Results

### Runtime Performance
- **Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB), PyTorch `2.14.1+cu126`, Ultralytics `8.4.226`
- **Measured Throughput**: **23.8 FPS** average (measured from frame 30 to end of video with display enabled)

### Helmet Detector Evaluation (`runs/detect/val-5`)
Evaluated on the held-out `helmet-motorcycle--3` test split (`65` images, `84` instances; excluded from the merged training set):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 65 | 84 | **0.915** | **0.912** | **0.956** | **0.615** |
| `helmet` | 43 | 49 | 0.971 | 0.939 | 0.986 | 0.667 |
| `no_helmet` | 32 | 35 | 0.859 | 0.886 | 0.925 | 0.564 |

Inference speed during validation: `1.4 ms` preprocess, `6.3 ms` inference, `3.9 ms` postprocess per image.

### License Plate Detector Evaluation (`runs/detect/val-8`)
Evaluated on the `License-Plate-Recognition-13` test split (`1,020` images, `1,085` instances):

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `License_Plate` | 1,020 | 1,085 | **0.984** | **0.943** | **0.965** | **0.679** |

Inference speed during validation: `1.8 ms` preprocess, `3.6 ms` inference, `1.4 ms` postprocess per image.

### Training & Evaluation Plots

| Helmet Training Curves (`train-6`) | Helmet Test Confusion Matrix (`val-5`) | Plate Test Confusion Matrix (`val-8`) |
| :---: | :---: | :---: |
| ![Helmet Training Curves](runs/detect/train-6/results.png) | ![Helmet Confusion Matrix](runs/detect/val-5/confusion_matrix_normalized.png) | ![Plate Confusion Matrix](runs/detect/val-8/confusion_matrix_normalized.png) |

### Sample Plate & Violation Captures

High-resolution crops automatically extracted from native frames via `crop_orig()` and saved under `demo/samples/`:

| Capture | Vehicle / Event | Detector Conf | OCR Output (`fast-plate-ocr`) | Readable Plate / Notes |
| :---: | :--- | :---: | :--- | :--- |
| <img src="demo/samples/plate_DL4CAS5490_car.png" width="180" alt="DL4CAS5490"> | Car (`id259`) | — | — | `DL4CAS5490` |
| <img src="demo/samples/plate_DL13C3096_car.png" width="180" alt="DL13C3096"> | Car (`id1`) | `0.76` | `DL13309` | `DL13C3096` |
| <img src="demo/samples/plate_MH01EM1749_cab.png" width="180" alt="MH01EM1749"> | Cab (`id111`) | `0.69` | `WH01EW174` | `MH01EM1749` (yellow commercial plate) |
| <img src="demo/samples/plate_MH03EL3973_car.png" width="180" alt="MH03EL3973"> | Car (`id1214`) | `0.69` | `MWJEL977` | `MH03EL3973` |
| <img src="demo/samples/plate_MH03EL7610_car.png" width="180" alt="MH03EL7610"> | Car (`id354`) | `0.69` | `M0001T` | `MH03EL7610` |
| <img src="demo/samples/violation_id149_no_helmet.png" width="110" alt="No Helmet Violation"> | Motorcycle (`id149`) | — | — | `NO HELMET` fallback rider evidence (pillion unhelmeted) |

---

## Project Structure

```text
.
├── Smart_Traffic_Camera.ipynb            # Main multi-model pipeline + model evaluations
├── Helmet_Detection.ipynb                # Roboflow dataset download, merge, and helmet model training
├── Number_plate_Detection.ipynb          # Plate dataset setup and inference testing
├── demo/
│   ├── demo_preview.gif                  # Inline README preview (ID:149 NO HELMET + plate tracking)
│   ├── demo_output.mp4                   # Full 20.8s annotated H.264 demo video
│   └── samples/                          # Curated plate crops & helmet violation capture
├── runs/
│   └── detect/
│       ├── train-6/weights/best.pt       # Trained YOLOv8n helmet detector
│       ├── train-6/results.png           # Training loss & metric curves
│       ├── val-5/                        # Helmet test-split evaluation plots
│       └── val-8/                        # Plate test-split evaluation plots
├── License-Plate-Recognition-13/
│   ├── best.pt                           # Trained YOLOv8n license plate detector
│   └── data.yaml                         # Plate dataset config
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

*(Base weights like `yolov8s.pt` / `yolov8n.pt`, raw Roboflow image folders, test videos, raw `output_videos/`, and generated logs/crops in `saved_plates/` are excluded via `.gitignore`.)*

---

## Setup & Usage

### 1. Environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

If you have an NVIDIA GPU, install PyTorch with CUDA support matching your driver (see [pytorch.org](https://pytorch.org/get-started/locally/)) so `device=0` and `onnxruntime-gpu` run on GPU.

### 2. Configure Input & Paths

In `Smart_Traffic_Camera.ipynb` (main pipeline cell), update the settings block as needed:

```python
VIDEO_SOURCE = "traffic.mp4"   # 0 = webcam, or "video.mp4" / "rtsp://..."
helmet_model = YOLO("runs/detect/train-6/weights/best.pt")
plate_model = YOLO("License-Plate-Recognition-13/best.pt")
```

> Note: Both fine-tuned weights (`runs/detect/train-6/weights/best.pt` and `License-Plate-Recognition-13/best.pt`) are already included in this repository (`~6.5 MB` each), while `yolov8s.pt` and `fast-plate-ocr` download automatically on first run. If you run the training notebooks to re-download datasets from Roboflow, set your own `ROBOFLOW_API_KEY` (see `.env.example`).

### 3. Run

Open `Smart_Traffic_Camera.ipynb` and run the main pipeline cell.
- A live window (`Traffic Monitor`) displays tracked boxes, `NO HELMET` alerts in red, optical-flow-locked plate boxes in cyan/blue, and live FPS.
- Press `ESC` to stop early and flush any vehicles still on screen through the OCR queue.

---

## Output Format (`vehicle_log.csv`)

Each vehicle that stays tracked for at least `MIN_FRAMES` (`15`) frames generates a row upon leaving the scene:

| Column | Description |
| :--- | :--- |
| `vehicle_id` | ByteTrack object ID |
| `vehicle_type` | Detected vehicle class (`car`, `motorcycle`, `bus`, `truck`, `bicycle`) |
| `entry_time` / `exit_time` | Timestamps when the vehicle first appeared and exited |
| `helmet_status` | `NO HELMET`, `Helmet OK`, `Not checked`, or `N/A` (non-two-wheelers) |
| `plate_detected` | `Yes` / `No` |
| `plate_text` | Alphanumeric OCR output from `fast-plate-ocr` |
| `plate_format_valid` | `Yes` / `No` against Indian plate regex (`^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$`) |
| `plate_det_conf` | Highest plate detection confidence saved |
| `plate_image` | Filename of best plate crop inside `saved_plates/` |
| `violation_image` | Fallback full rider/bike crop if `NO HELMET` was flagged without a plate |

If `vehicle_log.csv` is open in Excel during a run, `PermissionError` is caught and rows are buffered in memory until the next write succeeds (or flushed to `vehicle_log_backup.csv` on exit).

---

## Known Limitations

- **Input video required**: `VIDEO_SOURCE` defaults to `"traffic.mp4"`; provide a local traffic clip or switch to `0` for webcam / an RTSP stream URL.
- **Class flicker across frames**: `v["type"]` is recorded on a vehicle's first frame while per-frame checks use the current frame's class, so occasional `car`/`motorcycle` or `bus`/`truck` flicker in ByteTrack can cause filename vs CSV mismatches.
- **OCR on low-resolution video**: Running on 640px-wide stock test clips produces tiny plate crops (under ~1 KB) and non-Indian plates, which lowers OCR accuracy; higher-resolution (`1080p`+) roadside footage gives much cleaner crops for `fast-plate-ocr`.
