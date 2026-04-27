# Flick Gesture Control

Windows tray app for controlling desktop actions with webcam hand gestures. The app uses MediaPipe hand tracking, OpenCV for the camera view, `pystray` for the system tray, and `pycaw` for Windows audio control.

## Features

- Runs from the system tray instead of a normal app window
- Uses a webcam to detect hand gestures in real time
- Supports gesture-triggered desktop actions such as:
  - typing a word or phrase
  - mute toggle
  - media play/pause
  - media next track
  - continuous volume control
  - continuous scrolling
- Lets you reassign gesture actions from the tray menu

## Current Gesture Set

The detector and action dispatcher communicate using these gesture labels:

- `OPEN_PALM`
- `CLOSED_FIST`
- `THUMBS_UP`
- `PINCH`
- `UNKNOWN`

## Project Structure

Core files:

- `main.py` - tray icon, app lifecycle, calibration flow, detector thread startup/shutdown
- `detector.py` - webcam loop, MediaPipe hand landmark detection, gesture classification, OpenCV overlay
- `actions.py` - gesture-to-action dispatch, cooldown logic, audio control, text/media actions
- `calibration.py` - OpenCV-based pinch calibration window
- `config.py` - thresholds, constants, UI sizing, detector settings, action defaults

Other important files:

- `gesture_map.json` - persisted gesture-to-action mapping used at runtime
- `hand_landmarker.task` - MediaPipe hand landmarker model asset
- `requirements.txt` - Python dependencies
- `gesture_control_prompt.md` - full product/spec reference

## Requirements

- Windows
- Python 3.10+ recommended
- A webcam

## Installation

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure `hand_landmarker.task` is present in the project root.

## Run

```bash
python main.py
```

The app starts in the system tray.

## Usage

1. Launch the app with `python main.py`.
2. Right-click the tray icon and choose `Enable`.
3. Complete calibration in the camera window:
   - hold your open hand in frame
   - press `Space` to begin sampling
   - wait for calibration to finish
4. Use gestures in front of the camera.
5. Press `Q` in the camera window to hide the preview without disabling detection.
6. Use the tray menu to show the camera again, disable detection, or quit.

## Gesture Configuration

Gesture actions are stored in `gesture_map.json`.

From the tray menu you can reassign actions for:

- `THUMBS_UP`
- `CLOSED_FIST`
- `OPEN_PALM`
- `PINCH`

Supported discrete actions:

- `type_word`
- `mute_toggle`
- `media_play_pause`
- `media_next`
- `nothing`

Supported continuous actions:

- `volume`
- `brightness`
- `scroll`
- `nothing`

Notes:

- `type_word` prompts for the text to send, then presses Enter after typing it
- `brightness` is listed in the menu but is not implemented yet in `actions.py`
- if the gesture map file is missing, the app writes defaults from `config.py`

## Default Runtime Behavior

- Non-pinch gestures require repeated stable detection before dispatch
- Discrete actions use a cooldown to avoid repeated triggers
- Pinch input is smoothed before being sent to the action layer
- Volume display is shown in the camera overlay when the preview is visible
- Tray icon color indicates whether detection is enabled

## Important Configuration

Key values live in `config.py`. Current defaults include:

- `STABILITY_FRAMES = 25`
- `COOLDOWN_SECONDS = 1.5`
- `PINCH_THRESHOLD = 0.10`
- `PINCH_SMOOTHING_WINDOW = 5`
- `SHOW_CALIBRATION_EVERY_TIME = False`
- `CAMERA_INDEX = 0`

You can also adjust camera resolution, detection confidence thresholds, overlay styling, and tray icon behavior there.

## Notes and Limitations

- Windows only
- The app depends on `pycaw` for audio integration
- Thumb detection logic is currently tuned around the existing implementation in `detector.py`
- Only the first detected hand is used
- The checked-in `gesture_map.json` may differ from `config.py` fallback defaults

## Troubleshooting

- If the camera does not open, verify that `CAMERA_INDEX` in `config.py` matches your webcam.
- If hand tracking fails at startup, confirm that `hand_landmarker.task` exists in the project root.
- If tray actions do nothing, check whether the selected gesture action is set to `nothing`.
- If audio control fails, verify that Windows audio devices are available and `pycaw` is installed correctly.
