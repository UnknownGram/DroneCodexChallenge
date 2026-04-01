# AI Assistant Drone

This project is a starting point for a Raspberry Pi 4 companion-computer stack that:

- reads a single camera feed on a background thread
- detects and tracks a person with YOLO
- sends gentle follow-me velocity commands to a Pixhawk 4
- runs an OpenAI-backed assistant for drone status and voice/text commands

The design keeps flight-critical control on the Pixhawk and uses the Pi for high-level behavior only.

## Important Safety Notes

- Test in `SITL` before you ever spin props.
- Start with no props when validating camera, tracking, and MAVLink connectivity.
- Do not enable follow mode around people until you have verified your tuning in an open area.
- This code does not provide obstacle avoidance. Add range sensing before any real-world autonomous follow.
- Keep an RC transmitter ready for mode override, hold, RTL, and disarm.

## Project Layout

```text
src/ai_drone/
  app.py
  config.py
  assistant/
  control/
  drone/
  vision/
```

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Raspberry Pi OS, you may also need system packages:

```bash
sudo apt install libatlas-base-dev portaudio19-dev python3-opencv
```

## Environment

Copy `.env.example` to `.env` and update values:

```bash
cp .env.example .env
```

Key values:

- `OPENAI_API_KEY`
- `DRONE_CONNECTION_STRING`
- `YOLO_MODEL_PATH`
- `FOLLOW_ENABLED_ON_BOOT`

## Run

```bash
PYTHONPATH=src python3 -m ai_drone.app
```

## Expected Workflow

1. Boot the Pi and connect to the Pixhawk.
2. Launch the app.
3. Confirm camera and telemetry are healthy.
4. Put the drone in a safe GPS-guided state.
5. Start follow mode from the console or the assistant.

## Voice and Assistant Notes

This scaffold includes:

- speech-to-text through OpenAI transcription
- assistant reasoning through the OpenAI Responses API
- text-to-speech through OpenAI TTS

If you do not want voice yet, set `VOICE_ENABLED=false` and use the console instead.

For a Bluetooth headset, set:

- `VOICE_INPUT_DEVICE` to the headset mic device name or numeric index
- `VOICE_OUTPUT_DEVICE` to the headset speaker device name or numeric index

You can list detected devices with:

```bash
PYTHONPATH=src python3 -m ai_drone.app
```

Then in the console:

```text
audio-devices
```

## Commands

Console commands:

- `guided`
- `takeoff <meters>`
- `follow`
- `stop`
- `hold`
- `land`
- `rtl`
- `status`
- `audio-devices`
- `say <message>`
- `listen`
- `quit`

The assistant can map natural language onto the same command set.
