# Face Recognition with OpenCV

Real-time face detection and recognition from a webcam, built with Python and OpenCV. It captures face images for each person, trains a recognizer on them, and then names the people it sees on the live camera feed.

It uses two classic computer vision techniques:

- **Haar cascade classifier** (the Viola–Jones method) to find faces in each frame
- **LBPH (Local Binary Patterns Histograms)** to recognize whose face it is

Both run in real time on an ordinary laptop CPU. No GPU or deep learning framework is needed.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[Detect faces<br/>Haar cascade]
    B --> C[Save grayscale face crops<br/>dataset/User.ID.N.jpg]
    C --> D[Train LBPH recognizer<br/>trainingData.yml]
    D --> E[Live recognition<br/>name drawn on each face]
    A --> E
```

1. **Detect.** Each frame is converted to grayscale and scanned with OpenCV's pre-trained frontal face Haar cascade. It returns a box around every face it finds.
2. **Collect.** For each person you assign a numeric ID and capture about 50 cropped face images from the webcam.
3. **Train.** The LBPH recognizer turns every face image into a histogram of local texture patterns and learns which histograms belong to which ID. The trained model is saved to `trainingData.yml`.
4. **Recognize.** On the live feed, every detected face is compared against the trained model. The closest ID is mapped to a name and drawn under the face.

### Why these methods

| | Haar cascade + LBPH | Deep learning (for example FaceNet, dlib, InsightFace) |
| --- | --- | --- |
| Speed on CPU | Real time | Slower without a GPU |
| Training data per person | About 50 images | Pre-trained models, few images |
| Accuracy | Good in controlled lighting, facing the camera | Much better across angles and lighting |
| Setup | One pip package | Larger dependencies and model files |

This project is a good way to understand the fundamentals of face detection and recognition. For production use, a modern deep learning model is far more accurate.

## Project structure

| File | What it does |
| --- | --- |
| `1.Face Detection.py` | Opens the webcam and draws a box around every detected face. A quick check that the camera and cascade work. |
| `2.Dataset Creator for Face Detection.py` | Asks for a numeric ID, then saves 51 grayscale face crops of that person to `dataset/`. |
| `3.trainer.py` | Trains the LBPH recognizer on every image in `dataset/` and saves the model to `trainingData.yml`. |
| `4.Detector.py` | Loads `trainingData.yml` and labels faces on the live webcam feed with their names. |
| `haarcascade_frontalface_default.xml` | OpenCV's pre-trained frontal face detector. |
| `xml_to_csv.py` | Not used by the pipeline. See [Known limitations](#known-limitations). |

Files created when you run it (not in the repository):

| Path | Created by |
| --- | --- |
| `dataset/User.<ID>.<N>.jpg` | `2.Dataset Creator for Face Detection.py` |
| `trainingData.yml` | `3.trainer.py` |

## Requirements

- Python 3.8 or newer
- A webcam
- These Python packages:
  - `opencv-contrib-python`: OpenCV **with the extra modules**. The face recognizer (`cv2.face`) is only in this package, not in plain `opencv-python`.
  - `numpy`
  - `Pillow`

## Installation

```bash
git clone https://github.com/sai-kiran14/facerecognition.git
cd facerecognition

python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate

pip install opencv-contrib-python numpy Pillow
mkdir dataset
```

If you already have plain `opencv-python` installed, remove it first so the two packages don't clash:

```bash
pip uninstall opencv-python
pip install opencv-contrib-python
```

## Usage

Run every script from the project folder. The file names contain spaces, so keep the quotes.

### Step 1: Check face detection

Before running this script, open `1.Face Detection.py` and change the cascade path on line 4 to:

```python
faceDetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
```

Then run it:

```bash
python "1.Face Detection.py"
```

A window opens with a blue box around each face. Press **q** to quit.

### Step 2: Capture faces for each person

```bash
python "2.Dataset Creator for Face Detection.py"
```

1. Enter a **number** as the ID, for example `1`. It must be a whole number, because the trainer reads it as one.
2. Look at the camera. The script saves 51 face images to `dataset/` and then closes on its own.
3. Move your head slightly and change your expression while it captures. Varied images make recognition more reliable.
4. Run it again with a new ID (`2`, `3`, …) for each additional person.

Images are saved as `dataset/User.<ID>.<sample number>.jpg`.

### Step 3: Train the recognizer

```bash
python "3.trainer.py"
```

It shows each training image briefly, then writes the trained model to `trainingData.yml`. Run it again whenever you add or remove people.

### Step 4: Recognize faces live

First, set the names. In `4.Detector.py`, the `if id == …` lines map each ID to the name shown on screen. Change them to match the IDs you used in step 2:

```python
if id == 1:
    cv2.putText(img, "Alice", (x, y + h), font, 4, (255, 255, 255), 2, cv2.LINE_AA)
elif id == 2:
    cv2.putText(img, "Bob", (x, y + h), font, 4, (255, 255, 255), 2, cv2.LINE_AA)
```

Then run it:

```bash
python "4.Detector.py"
```

Each detected face gets a box and a name. Press **q** to quit.

## Configuration

All settings are in the scripts themselves.

| Setting | Where | Default | What it changes |
| --- | --- | --- | --- |
| Camera | `cv2.VideoCapture(0)` in every script | `0` | Use `1`, `2`, … for an external camera. |
| Scale factor | `detectMultiScale(gray, 1.3, 5)` | `1.3` | Lower (for example `1.1`) finds smaller or farther faces but is slower. |
| Min neighbors | `detectMultiScale(gray, 1.3, 5)` | `5` | Higher means fewer false detections but may miss some faces. |
| Images per person | `if sampleNum > 50` in the dataset creator | 51 | More images usually improve accuracy. |
| Label size | `font, 4` in the detector | `4` | Font scale of the name. `1` or `2` fits better on most screens. |

## Known limitations

- **Unknown people get a known name.** `4.Detector.py` ignores the confidence value that `rec.predict()` returns, so every face is labeled with the closest trained ID, even a stranger. For LBPH, a *lower* confidence value means a closer match. To label unfamiliar faces as unknown, check it before choosing a name:

  ```python
  id, conf = rec.predict(gray[y:y+h, x:x+w])
  if conf > 70:  # tune for your camera and lighting
      id = 0     # falls through to the blank label
  ```

- **Hard-coded path in step 1.** `1.Face Detection.py` loads the cascade from `D:/SOURCE CODE/…`. Change it as shown in [step 1](#step-1-check-face-detection).
- **The `dataset/` folder must exist.** If it's missing, OpenCV silently fails to save images and training finds nothing.
- **Only images in `dataset/`.** The trainer reads every file in the folder, so a stray file (such as macOS's `.DS_Store`) makes it crash. Delete anything that isn't a captured face image.
- **The dataset creator can't be stopped with q.** It runs until it has saved 51 images. Use **Ctrl+C** in the terminal to stop it early.
- **Lighting and angle matter.** Haar cascades find faces looking at the camera, and LBPH works best when training and live lighting are similar.
- **`xml_to_csv.py` is not part of the pipeline.** It's written for image annotation files (Pascal VOC format) used by object detection tools. Run against the Haar cascade file, it finds no annotations and writes an empty CSV (it also needs a `recognizer/` folder to exist). You can ignore it.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `AttributeError: module 'cv2' has no attribute 'face'` | Install `opencv-contrib-python` (and uninstall `opencv-python`). See [Installation](#installation). |
| The camera window is black or doesn't open | Make sure no other app is using the camera. On macOS, allow camera access for your terminal in **System Settings → Privacy & Security → Camera**. Try another index in `cv2.VideoCapture(…)`. |
| `cv2.error … (-215:Assertion failed) !_src.empty()` | The camera returned no frame. Same fixes as above. |
| No images appear in `dataset/` | Create the folder (`mkdir dataset`) and run the script from the project folder. |
| `ValueError: invalid literal for int()` in the trainer | A file in `dataset/` isn't named `User.<number>.<number>.jpg`. Remove it. |
| Faces are recognized as the wrong person | Capture more varied images per person, keep lighting consistent, and add the confidence check from [Known limitations](#known-limitations). |

## Privacy

Face images are biometric data. Only capture people who have agreed to it, and keep the `dataset/` folder and `trainingData.yml` out of public repositories. Adding them to a `.gitignore` file is the easiest way:

```
dataset/
trainingData.yml
```

## Possible improvements

- Read the confidence value to show "Unknown" for unfamiliar faces
- Store ID-to-name mappings in a file instead of in the code
- Use a deep learning face recognizer (for example the `face_recognition` library or OpenCV's DNN module) for better accuracy across angles and lighting
- Add a `requirements.txt` and command-line options for camera index and sample count

## Built with

- [Python](https://www.python.org/)
- [OpenCV](https://opencv.org/) with the [contrib modules](https://github.com/opencv/opencv_contrib) (Haar cascades, LBPH face recognizer)
- [NumPy](https://numpy.org/)
- [Pillow](https://python-pillow.org/)

The file `haarcascade_frontalface_default.xml` comes from the OpenCV project and keeps its original license, which is included at the top of the file.
