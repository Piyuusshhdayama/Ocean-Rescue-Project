# Ocean Rescue Monitor

A Streamlit dashboard for monitoring uploaded video, a webcam, or an RTSP/HTTP(S)
CCTV stream. It runs YOLO11 person detection with ByteTrack tracking, draws a
software-only safe/danger split, and raises a local alert when a tracked person
crosses from the safe side into the danger side. Each alert saves a snapshot and
a CSV row, and can optionally send a Telegram message.

> **Limitation:** this is a college demonstration, not a certified life-safety
> system. The model detects the COCO `person` class. It does not determine whether
> someone is swimming, distressed, or drowning. Do not use it as the only means of
> emergency response.

## Requirements

- Python 3.10 or newer. Developed on Windows; the webcam backend (`CAP_DSHOW`) and
  the siren (`winsound`) are Windows-only.
- Packages in `requirements.txt`: Streamlit, streamlit-image-coordinates,
  python-dotenv, Ultralytics, OpenCV, NumPy, and `lap` (used by ByteTrack).
- `yolo11n.pt` is included in the project and is loaded from disk.
- FFmpeg is optional. If it is on `PATH`, uploaded-video output is converted to
  H.264 for browser playback.

## Setup and run

```powershell
cd "path\to\OpenCV Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the URL Streamlit prints (normally `http://localhost:8501`). The dashboard
starts in **Live Camera / CCTV** mode.

To use the `.env` file, copy `.env.example` to `.env` and fill in any values you
need. `.env` is ignored by Git.

| Variable | Purpose |
|---|---|
| `OCEAN_YOLO_MODEL` | YOLO weights file (default: the bundled `yolo11n.pt`) |
| `OCEAN_VIDEO_PATH` | Default path shown in the Uploaded Video mode (default: empty) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Telegram credentials (optional) |
| `OCEAN_OUTPUT_DIR` | Output folder (default: `data`) |

## Monitoring modes

### Live Camera / CCTV

1. Leave **Input mode** on *Live Camera / CCTV*.
2. Use the webcam index (default `0`), or enter an RTSP, RTSPS, HTTP, or HTTPS
   URL in **Optional CCTV RTSP/HTTP URL**. The field is masked, and the URL and
   credentials are not written to incident records or error messages. Use only
   streams you are authorized to monitor.
3. Click **Start Monitoring**. Frames are captured on one thread and YOLO/ByteTrack
   runs on another, so inference does not hold up the preview. The page shows the
   live camera image and the latest YOLO-processed frame.
4. Click **Stop Monitoring** to release the camera and stop the worker threads.

Webcam capture requests 640×480. The camera is owned by one monitor at a time. If
the dashboard stops sending its heartbeat for 5 seconds, monitoring stops and the
camera is released.

### Uploaded Video

1. Select *Uploaded Video*.
2. Upload a file (mp4, avi, mov, mkv) or enter a local path in **Video file path**.
3. Click **Start Video Monitoring**. The whole clip is processed by default.
4. The annotated output is saved to `data/` and played back in the page. If FFmpeg
   converts it successfully, the H.264 copy is used for playback.

**Run clearly labelled synthetic workflow test** uses a simulated marker instead of
YOLO. Its frames, alerts, and CSV rows are labelled `SIMULATED`. It is for testing
the workflow only and is not an AI detection.

## Zones and settings

- **Boundary:** a horizontal line at **Horizontal danger boundary Y (%)**, default
  50. It spans the full width.
- **Danger zone side:** `lower` (default) or `upper`. The other side is safe. Safe
  areas are tinted blue and danger areas red in the overlay.
- **Confidence:** YOLO confidence threshold, default `0.15`. Detections below it
  are not counted or alerted on, but low-confidence boxes still feed the tracker.
- **Process every Nth frame** (default `1`) and **Maximum frames** (default `0` =
  whole video).
- **Repeat-alert cooldown** (default 30 s). A track that stays in danger does not
  alert again. It can alert again after returning to safety, once the cooldown
  has passed.
- A crossing is confirmed only when a track moves from safe to danger. A person
  who first appears already in the danger zone does not trigger an alert.

### Water polygon (optional)

Open **Advanced settings** → **Configure water region**. Click **Load frame to
mark water region**, click at least three boundary points on the frame, then choose
**Use marked vertices** and **Save polygon for this source**. Coordinates are
normalized (0–1) to the original frame and saved to `data/water_regions.json`, one
entry per camera or video. You can also type `x,y` vertices directly. **Reset
polygon** removes the saved polygon.

A tracked person is eligible when the body centre, the bottom-centre point, or at
least 25% of the bounding box lies inside the polygon.

Without a polygon, the water gate is off and every tracked person is eligible for
zone checks and alerts. The dashboard shows a warning in that case.

Eligibility is tested only at the frame where the crossing happens. A person who
crosses outside the polygon and then enters it while in the danger zone does not
alert.

## Alerts, siren, and incidents

On each confirmed crossing the app:

- shows a danger banner in the dashboard;
- saves a JPEG of the person (cropped where possible) to `data/snapshots/`;
- appends a row to `data/incidents.csv` with the UTC timestamp, camera ID, track
  ID, video time and frame number, a simulated flag, and the Telegram status;
- starts the local siren (Windows only), which plays for **5 seconds**. Use
  **Mute Siren** / **Unmute Siren** or **Stop Siren** to control it. A crossing
  while the siren is already sounding does not extend it.
- sends a Telegram message with the snapshot, if credentials are set.

Uploaded-video processing stops the siren when it finishes, so the siren is not
heard after the clip has been processed.

The **Incident History** page lists the most recent incidents with snapshot
previews and a CSV download.

### Telegram

Enter the bot token and chat ID in **Rescue team notifications**, or set the
environment variables. **Send Test Telegram Message** sends a text-only test and
shows Telegram's HTTP status and `ok` value.

The status "accepted by Telegram API" means Telegram accepted the request. It does
not confirm that a phone received the message. Notifications are sent on a
background worker, so network delays do not stop frame processing. A rate-limit
response (HTTP 429) with a short `retry_after` is retried once. Other failures are
not retried, because Telegram may already have accepted the request.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite has 92 tests. They use mocks for the camera, YOLO, Telegram, and siren
where needed, so they do not need a real camera, network access, or audio output.
They cover zone crossings, cooldown and re-entry, water-polygon eligibility,
live-capture failures and cleanup, camera ownership and watchdog release, the
MJPEG preview, RTSP URL validation and credential masking, incident CSV and
snapshots, Telegram success and failure paths, siren control, and video output
verification.

## Troubleshooting

- **Camera will not open:** close other apps that use the camera, check Windows
  camera privacy settings, try another webcam index, or use Uploaded Video.
- **"Another dashboard session is using the camera":** stop monitoring in the
  other browser tab, or wait about 5 seconds for the watchdog to release it.
- **CCTV connection failed:** check the URL, credentials, network, and that the
  OpenCV build supports the stream's protocol.
- **No person boxes or no crossings:** the person may be small or partly
  submerged. Check the raw and accepted previews, the confidence value, and the
  water polygon.
- **Telegram fails:** check the bot token, the chat ID, and that the bot can message
  that chat. Use the test button to confirm.
- **Processed video will not play:** the verified OpenCV MP4 is kept as a download
  when H.264 conversion is not available.
