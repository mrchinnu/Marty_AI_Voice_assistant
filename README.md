# Marty AI Voice Assistant

Marty is an AI voice companion for older adults and people with dementia or memory difficulties. It combines speech recognition, text-to-speech, a local LLaMA model through Ollama, Google Calendar, SQLite reminders, and optional Marty Robot gestures.

The assistant uses a wake word, holds short interactive conversations, schedules one-time or recurring reminders, checks upcoming calendar events, and gives voice and visual/physical feedback. It is designed as an assistive research prototype, not as a medical device or a replacement for professional care.

## Features

- Wake-word activation with `Hey Marty`, `Okay Marty`, `Hi Marty`, or similar variants
- Hybrid speech recognition:
  - Google Speech Recognition when connected to the internet
  - Vosk for offline recognition
- Text-to-speech with configurable pyttsx3 voices and speaking speed
- Natural-language conversations powered by LLaMA through Ollama
- Persistent short-term conversation context and interaction memory
- One-time and recurring reminders stored in SQLite
- Daily, weekly, monthly, and interval-style scheduling
- Google Calendar event creation and schedule reading
- Proactive calendar alerts approximately one hour, 20 minutes, and five minutes before events
- Reminder completion checks and optional 10-minute snooze follow-ups
- Optional Marty Robot V2 control:
  - Stand straight
  - Dance
  - Walk
  - Wave
  - LED color changes
  - Eye expressions and visual reactions
- Standby mode that disables robot movement while retaining voice-only reminders

## Technology

- Python
- Vosk and SoundDevice
- Google Speech Recognition
- pyttsx3
- Ollama with LLaMA
- APScheduler
- SQLite
- Google Calendar API
- dateparser
- MartyPy
- NumPy

## Project Files

The application creates or uses these files in its working directory:

| File | Purpose |
| --- | --- |
| `marty_ai.db` | SQLite database containing reminder records |
| `conversation_memory.json` | Persistent conversation preferences and interaction history |
| `token.json` | Authorized Google Calendar credentials |
| `client_secret_*.json` | OAuth credentials downloaded from Google Cloud |

The Vosk speech model and local Ollama model are stored outside the project.

## Requirements

- Python 3.10 or newer
- Microphone and speakers
- Internet access for Google STT, Google Calendar, and initial setup
- Ollama for local LLaMA conversations
- A Vosk speech model for offline recognition
- A Google Cloud OAuth client for Calendar integration
- An optional Marty Robot V2 and network access to it

Install the Python dependencies:

```bash
pip install numpy sounddevice vosk pyttsx3 dateparser apscheduler requests
pip install SpeechRecognition google-auth google-auth-oauthlib google-api-python-client pytz martypy
```

On Linux, additional system packages may be required for audio and text-to-speech. On Windows, use a compatible Python build and install the appropriate audio drivers.

## Ollama Setup

Install Ollama and download the model used by the application:

```bash
ollama pull llama3.2
ollama serve
```

The default endpoint is `http://localhost:11434/api/chat`. The model and endpoint can be changed in the source configuration:

```python
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"
```

## Vosk Setup

Download a Vosk speech model and set `MODEL_PATH` to its directory:

```python
MODEL_PATH = r"C:\path\to\vosk-model"
```

Example model directories should contain the Vosk model files, including `conf`, `graph`, and `am` directories. Google STT is preferred when internet access is available; Vosk is used when Google STT cannot be reached.

## Google Calendar Setup

1. Open Google Cloud Console.
2. Create or select a project.
3. Enable the Google Calendar API.
4. Configure an OAuth 2.0 Desktop application.
5. Download the client credentials JSON file.
6. Place the file in the project directory with a name beginning with `client_secret_` and ending in `.json`.

On the first run, a browser window will open and request Calendar access. The authorized credentials are saved as `token.json`. The application requests only the Google Calendar scope.

The timezone used for Calendar events is currently UTC. To use another timezone, change the timezone configuration in `create_event()` and ensure reminder parsing uses the same timezone.

## Marty Robot Setup

Set the robot's IP address before starting the application:

```bash
export MARTY_HOST="192.168.1.50"
```

Or use the default configured in the source:

```python
MARTY_HOST = os.getenv("MARTY_HOST", "10.171.50.23")
```

The robot connection is optional. If MartyPy or the configured robot is unavailable, Marty-specific actions are reported as unavailable while the rest of the assistant can continue running.

## Running the Assistant

Make sure Ollama is running and that the Vosk model path, Calendar credentials, and Marty host are configured.

If the source is saved as `marty_ai_voice_assistant.py`, start it with:

```bash
python marty_ai_voice_assistant.py
```

Stop the application with `Ctrl+C`. Pending data is saved and the reminder scheduler is shut down.

## Usage

Say a wake word to begin an active listening session:

```text
"Hey Marty"
"Okay Marty"
"Marty"
```

Example commands:

```text
"Remind me to take my medicine in 30 minutes"
"Schedule a doctor's appointment tomorrow at 3 PM"
"What is on my schedule today?"
"List my reminders"
"Cancel my appointment"
"Cancel all reminders"
"Dance"
"Walk three steps"
"Wave"
"Stand straight"
"Change the color to blue"
"Goodbye"
```

The assistant asks for a missing time, stores the resulting reminder, and schedules it through APScheduler. Calendar events are also created when Google Calendar authentication is available.

Say `done`, `goodbye`, `stop`, or `exit` to leave an active session. If no command is received for 60 seconds, the session returns to standby.

## Data and Privacy

- Conversation memory is stored locally in `conversation_memory.json`.
- Reminders are stored locally in `marty_ai.db`.
- Google Calendar data requires OAuth credentials and is only accessed using the configured Calendar scope.
- Speech may be sent to Google when Google Speech Recognition is available.
- Ollama runs locally, but the host and network running Ollama must be secured appropriately.
- Do not store passwords or sensitive medical instructions in source code or logs.

The reminder system can be used to support schedule adherence, but it should not be relied on for critical medication, emergency, or safety alerts.

## Troubleshooting

### Neither Vosk nor Google STT is available

Install SpeechRecognition or provide a valid Vosk model:

```bash
pip install SpeechRecognition vosk
```

Then verify `MODEL_PATH` points to an extracted Vosk model directory.

### Ollama cannot be reached

Check that Ollama is running and the model is installed:

```bash
ollama list
ollama serve
ollama pull llama3.2
```

### No microphone is detected

Run the application and review the listed audio devices. Set `DEVICE_INDEX` to a valid input-device index and make sure `DEVICE_RATE` matches the device configuration.

### Google Calendar authentication fails

Confirm that:

- The Google Calendar API is enabled.
- The OAuth client is configured as a Desktop application.
- A `client_secret_*.json` file exists in the working directory.
- `token.json` is removed when credentials or scopes need to be reauthorized.

### Marty is not connected

Verify `MARTY_HOST`, Wi-Fi connectivity, and that MartyPy supports the robot model. The application can still run without a robot.
