<div align="center">

# JustDanceOpenCV

A camera-powered dance game that turns a video into a playable routine.
Play along in your browser with webcam pose tracking and per-move scoring.

**React + Vite** · **Python + FastAPI** · **MediaPipe + OpenCV**

[Watch the demo](#see-it-in-action) · [Get started](#get-started) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [Controls](#controls)

</div>

---

## See it in action

[![Watch the gameplay demo](docs/demo-preview.jpg)](https://github.com/owencurt/JustDanceOpenCV/blob/main/docs/demo.mp4)

[Watch the 34-second demo](https://github.com/owencurt/JustDanceOpenCV/blob/main/docs/demo.mp4) — webcam tracking, automatic choreography, gold moves, and live scoring. The final score is illustrative.

## About the project

A Just Dance-inspired prototype that turns dance videos into playable routines. Upload a clip, let the app map the dancer's poses, and follow the routine on screen. Turn on your camera to get feedback as you move, or practice without a score.

- **Bring your own video.** The app analyzes one dancer and automatically creates a choreography chart.
- **Dance with feedback.** See your camera and tracked skeleton alongside move ratings, streaks, stars, and a running score.
- **Follow the next move.** On-screen pose guides show the current movement and what's coming up. Gold moves count double.
- **Build a local library.** Successfully analyzed videos and charts appear in **My songs**, ready to play again.
- **Make it yours.** Switch between video and pose guide, select saved charts, download generated choreography, or practice without scoring.

## How it works

```text
  Dance video                 Your webcam
       │                           │
       ▼                           ▼
  OpenCV decodes frames       Browser captures frames
       │                           │
       ▼                           ▼
  MediaPipe tracks poses ──► Compare movement and timing
       │                           │
       ▼                           ▼
  Choreography chart          Ratings, score & stars
```

The app samples poses from the uploaded video and groups them into movements. During play, the browser sends camera frames and the current playback time to the local Python server. MediaPipe tracks the player, and the scoring system compares their pose and movement against the routine. The browser displays the result as each move finishes.

For the best results, use a video with one dancer whose arms, torso, and legs stay visible. Crowds, cuts, and occluded limbs can make tracking less reliable. H.264 MP4 with AAC audio is a good starting format; videos can be up to **2 GiB** and **30 minutes**. If analysis doesn't work, you can still choose **Skip and practice**.

## Get started

### What you'll need

- Python 3 and Node.js with npm
- A modern browser and, for scoring, a webcam
- A dance video playable by both your browser and OpenCV
- The MediaPipe Pose Landmarker **Full** model (downloaded below)

### 1. Set up the project

```bash
git clone https://github.com/owencurt/JustDanceOpenCV.git
cd JustDanceOpenCV

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cd frontend
npm install
cd ..
```

On Windows, create the environment with `py -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. Use `python` in place of `python3` where needed.

### 2. Download the pose model

Download the [MediaPipe Pose Landmarker Full model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task) and place it at:

```text
models/pose_landmarker_full.task
```

The model is needed for automatic choreography and camera scoring. It is not included in the repository.

### 3. Start the app

On macOS or Linux, start both servers with:

```bash
./run_browser_dev.sh
```

Open **[http://127.0.0.1:5173](http://127.0.0.1:5173)**. Stop the servers with `Ctrl+C`.

<details>
<summary>Run the servers separately (including Windows)</summary>

From the project root, with the Python environment activated:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal:

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

</details>

### 4. Play

1. Select **Upload video** and choose a dance clip. Wait for the app to map the moves, or skip analysis to practice without scoring.
2. Select **Enable camera** and allow access if you want to be scored.
3. Select **Start dancing** and mirror the dancer on screen.
4. Find your analyzed videos under **My songs** the next time you play.

A fresh checkout includes example choreography charts, but not their video. You can practice those poses silently or upload your own video.

## Controls

| Key | Action |
| :---: | --- |
| `Space` | Play or pause |
| `M` | Mute or unmute |
| `R` | Reset |
| `F` | Toggle fullscreen |

Use the timeline to seek; seeking or changing charts resets the score. In **Settings**, you can toggle the countdown, show the pose guide in place of the video, choose choreography, and download an automatically generated chart.

## Tech stack

| Layer | Tools | What they do |
| --- | --- | --- |
| **Frontend** | React, Vite, JavaScript | Game interface, video playback, camera capture, pose guides, and HUD |
| **Backend** | Python, FastAPI, WebSockets | Local API, video analysis, game sessions, and real-time scoring |
| **Computer vision** | MediaPipe BlazePose, OpenCV | Pose landmark detection and video decoding |
| **Scoring** | NumPy, Python | Pose comparison, movement grouping, timing, and ratings |

The browser and backend communicate over WebSockets for analysis and live scoring. Playback time accompanies each camera frame so scoring follows the video rather than an independent clock.

<details>
<summary>Explore the project</summary>

```text
backend/              FastAPI endpoints, video analysis, sessions, and scoring
frontend/src/         React player, library, camera, guides, and controls
charts/               Example choreography charts
models/               Local pose model (download separately)
run_browser_dev.sh    Start the local development servers
```

Run the project checks from the repository root:

```bash
python -m unittest discover -s tests -v
cd frontend && npm run build
```

</details>

## Local data & privacy

Uploaded videos, generated charts, metadata, and cover images are saved in the local song cache on the machine running the server. That folder is ignored by Git. Saved videos use disk space in addition to their charts and covers. With the camera enabled, compressed frames are sent to the local Python server for scoring. The app does not request microphone access.

The development server is intended for local use. Anyone who can access the backend can browse and play its saved library, so keep it bound to your own machine.
