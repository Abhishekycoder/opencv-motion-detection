# Motion Detection — Frame Differencing

A beginner-friendly Python project that detects motion from a webcam or video file using **OpenCV frame differencing**.

---

## Project Structure

```
motion_detection/
├── motion_detector.py      ← Main script (run this)
├── requirements.txt        ← Python dependencies
├── utils/
│   ├── __init__.py
│   ├── frame_utils.py      ← Preprocessing & annotation
│   └── motion_utils.py     ← Frame diff & contour logic
├── output/                 ← Snapshots saved here
└── .vscode/
    └── launch.json         ← VS Code run config
```

---

## Setup

### 1. Open the folder in VS Code
```
File → Open Folder → select `motion_detection`
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
```
Activate it:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Run

**Option A — VS Code Run button**
Press `F5` or click **Run → Start Debugging** (uses `.vscode/launch.json`)

**Option B — Terminal**
```bash
python motion_detector.py
```

---

## Controls

| Key | Action |
|-----|--------|
| `q` | Quit the program |

Two windows open:
- **Live Feed** — original camera feed with green bounding boxes on detected motion
- **Difference Mask** — black-and-white binary mask showing changed pixels

---

## Configuration

Edit the constants at the top of `motion_detector.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `THRESHOLD_VALUE` | `25` | Pixel delta to count as changed (lower = more sensitive) |
| `MIN_CONTOUR_AREA` | `1500` | Ignore regions smaller than this (filters noise) |
| `BLUR_KERNEL_SIZE` | `(21, 21)` | Gaussian blur strength |
| `SAVE_SNAPSHOTS` | `True` | Save a .jpg to `/output` when motion fires |

### Use a video file instead of webcam
Change the `source` in the last line of `motion_detector.py`:
```python
run_motion_detection(source="videos/sample.mp4")
```

---

## How It Works

```
Capture Frame T  ──┐
                   ├──► cv2.absdiff() ──► cv2.threshold() ──► cv2.findContours() ──► Draw boxes
Capture Frame T+1 ─┘
```

1. **cv2.VideoCapture()** — read frames from webcam/file  
2. **cv2.cvtColor()** — convert to grayscale (faster comparison)  
3. **cv2.GaussianBlur()** — smooth out sensor noise  
4. **cv2.absdiff()** — subtract previous frame from current frame  
5. **cv2.threshold()** — turn the diff into a binary mask  
6. **cv2.findContours()** — find connected regions of change  
7. **cv2.boundingRect()** — draw green boxes around moving objects  

---

## Technologies

| Tool | Role |
|------|------|
| Python 3.8+ | Language |
| OpenCV (`cv2`) | Camera capture & image processing |
| NumPy | Pixel matrix operations |
| Webcam / CCTV / Video file | Input source |

---

## Output

Snapshots are saved to the `output/` folder as `snapshot_0000.jpg`, `snapshot_0001.jpg`, etc. whenever motion is first detected.
