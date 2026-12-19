"""
Marty V2 + LLaMA 3 Elderly-Care Voice Assistant  (v2.2)
-------------------------------------------------------
Voice + LLaMA + Calendar + Recurring reminders + HRI (eyes, gestures)

RESEARCH FOCUS:
1. Multimodal embodied screenless assistant for schedule adherence
   - Uses speech and gesture only (no screens/phones required)
   - Proactive reminders: 1 hour and 20 minutes before events
   - Conversational confirmation of task completion
   
2. Reducing loneliness through social interaction
   - Warm, compassionate personality tailored for elderly users
   - Regular conversational engagement
   - Nonverbal cues (gestures, eye expressions) for emotional connection
   - Encouragement and positive reinforcement
"""

import os, re, json, time, queue, threading, requests, sqlite3
from datetime import datetime, timedelta, timezone
import numpy as np
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import pyttsx3
import dateparser
from apscheduler.schedulers.background import BackgroundScheduler

# Optional: Google Speech Recognition (better accuracy, requires internet)
try:
    import speech_recognition as sr
    GOOGLE_STT_AVAILABLE = True
except:
    GOOGLE_STT_AVAILABLE = False

# Google Calendar
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
 
# Marty Robot
try:
    from martypy import Marty
    MARTY_AVAILABLE = True
except Exception as e:
    print(f"[MARTY IMPORT ERROR] {e}")
    MARTY_AVAILABLE = False

# -------------------------------------------------------
MODEL_PATH = r"C:\Users\91756\Downloads\model"
DB_PATH = "marty_ai.db"
OLLAMA_URL = "http://localhost:11434/api/chat"  # Using chat endpoint for better reliability
OLLAMA_MODEL = "llama3.2"  # Smaller model (2B params). Ollama API uses name without :latest tag
# Auto-detect: Uses Google STT when online, Vosk when offline
SCOPES = ["https://www.googleapis.com/auth/calendar"]
MARTY_HOST = os.getenv("MARTY_HOST", "10.171.50.23")

# Standby mode: when True, prevent any robot movements
MARTY_STANDBY = False

# Initialize scheduler
sched = BackgroundScheduler()
sched.start()

# --- Audio config ---
DEVICE_INDEX = None  # None = default device, or set specific index
DEVICE_RATE = 48000
VOSK_RATE = 16000
# -------------------------------------------------------

def list_audio_devices():
    """List all available audio input devices"""
    print("\n=== Available Audio Input Devices ===")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            default = " (DEFAULT)" if i == sd.default.device[0] else ""
            print(f"  [{i}] {dev['name']} - {dev['max_input_channels']} channels @ {dev['default_samplerate']} Hz{default}")
    print("=====================================\n")

# ---------- Speech output ----------
def list_available_voices():
    """List all available TTS voices"""
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    if voices:
        print("\n=== Available TTS Voices ===")
        for i, voice in enumerate(voices):
            print(f"  [{i}] {voice.name} (ID: {voice.id})")
        print("=====================================\n")
    return voices

def setup_tts():
    """Initialize and configure TTS for maximum clarity and understandability"""
    engine = pyttsx3.init()
    
    # Get available voices
    voices = engine.getProperty('voices')
    
    # Set speaking rate - slower for better understanding (words per minute)
    # Normal is ~200, we'll use 150-160 for clarity (slower = more understandable)
    engine.setProperty('rate', 150)
    
    # Set volume (0.0 to 1.0) - higher for clarity
    engine.setProperty('volume', 0.95)
    
    # Try to select a clearer voice
    # On Windows: prefer female voices (often clearer), on Linux/Mac: use best available
    preferred_voice = None
    selected_voice_name = None
    
    if voices:
        # Look for female voices first (usually clearer and more understandable)
        for voice in voices:
            voice_name = voice.name.lower()
            # Common female voice indicators (Windows SAPI5 voices)
            if any(indicator in voice_name for indicator in ['female', 'zira', 'hazel', 'susan', 'karen', 'samantha', 'linda']):
                preferred_voice = voice.id
                selected_voice_name = voice.name
                break
        
        # If no female voice found, try to find a clear male voice
        if not preferred_voice:
            for voice in voices:
                voice_name = voice.name.lower()
                # Avoid robotic voices, prefer natural, clear ones
                if not any(bad in voice_name for bad in ['robotic', 'whisper', 'low', 'distorted']):
                    preferred_voice = voice.id
                    selected_voice_name = voice.name
                    break
        
        # Fallback to first available voice
        if not preferred_voice and voices:
            preferred_voice = voices[0].id
            selected_voice_name = voices[0].name
    
    if preferred_voice:
        engine.setProperty('voice', preferred_voice)
        print(f"[TTS] Selected voice: {selected_voice_name} (Rate: 150 WPM, Volume: 95%)")
    else:
        print("[TTS] Using default voice settings")
    
    return engine

def speak(text, wait=True):
    """Speak text using TTS with priority and serialization"""
    if not text: return
    print(f"[SPEAK] {text}")
    global _tts_queue, _tts_started
    if '_tts_queue' not in globals():
        _tts_queue = queue.Queue()
        _tts_started = False
    if not _tts_started:
        def _tts_worker():
            engine = setup_tts()
            while True:
                raw, done = _tts_queue.get()
                try:
                    processed = raw.replace("'", "")
                    processed = re.sub(r'[^\w\s.,!?-]', '', processed)
                    engine.say(processed)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[TTS] Error: {e}")
                finally:
                    if done: done.set()
        threading.Thread(target=_tts_worker, daemon=True).start()
        _tts_started = True
    ev = threading.Event() if wait else None
    _tts_queue.put((text, ev))
    if ev:
        completed = ev.wait(timeout=8)
        if not completed:
            # Fallback: synchronous speak to guarantee audio output
            try:
                print("[TTS] Worker timeout, using synchronous fallback")
                engine = setup_tts()
                processed = text.replace("'", "")
                processed = re.sub(r'[^\w\s.,!?-]', '', processed)
                engine.say(processed)
                engine.runAndWait()
            except Exception as e:
                print(f"[TTS] Fallback error: {e}")

# ---------- Internet connectivity check ----------
def check_internet_connection(timeout=3):
    """Check if internet connection is available"""
    try:
        # Try Google first (most reliable)
        response = requests.get("https://www.google.com", timeout=timeout)
        return response.status_code == 200
    except:
        try:
            # Try a different endpoint as backup
            response = requests.get("https://www.cloudflare.com", timeout=timeout)
            return response.status_code == 200
        except:
            # If both fail, assume no internet
            return False

# ---------- Audio input + Vosk / Google STT ----------
vosk_model = None
rec = None
google_recognizer = None

# Initialize both STT methods for automatic switching
# Vosk (offline)
if os.path.exists(MODEL_PATH):
    try:
        vosk_model = Model(MODEL_PATH)
        rec = KaldiRecognizer(vosk_model, VOSK_RATE)
        rec.SetWords(True)
        print("[STT] Vosk initialized (offline mode available)")
    except Exception as e:
        print(f"⚠️ Failed to initialize Vosk: {e}")
        vosk_model = None
        rec = None
else:
    print(f"⚠️ Vosk model not found at {MODEL_PATH}")

# Google STT (online)
if GOOGLE_STT_AVAILABLE:
    try:
        google_recognizer = sr.Recognizer()
        print("[STT] Google Speech Recognition initialized (online mode available)")
    except Exception as e:
        print(f"⚠️ Failed to initialize Google STT: {e}")
        google_recognizer = None
else:
    print("⚠️ Google STT not available. Install: pip install SpeechRecognition")

# Check which method to use initially
if check_internet_connection() and google_recognizer:
    print("[STT] Internet detected - will use Google STT (more accurate)")
elif rec:
    print("[STT] No internet - will use Vosk (offline)")
else:
    raise FileNotFoundError("Neither Vosk nor Google STT available. Please install at least one.")

audio_q = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[AUDIO STATUS] {status}")
    mono = indata[:, 0] if indata.ndim > 1 else indata
    # Check audio level
    audio_level = np.abs(mono).mean()
    if audio_level > 0.01:  # Only process if there's actual audio
        data = (mono * 32767).astype(np.int16)
        # Better resampling: simple decimation for 48k→16k (3:1 ratio)
        if DEVICE_RATE == 48000 and VOSK_RATE == 16000:
            resampled = data[::3].astype(np.int16)
        else:
            # Fallback: linear interpolation
            ratio = VOSK_RATE / DEVICE_RATE
            new_len = int(len(data) * ratio)
            indices = np.linspace(0, len(data) - 1, new_len)
            resampled = np.interp(indices, np.arange(len(data)), data).astype(np.int16)
        audio_q.put(resampled.tobytes())

def start_audio_thread():
    def _runner():
        try:
            device_info = sd.query_devices(DEVICE_INDEX) if DEVICE_INDEX is not None else sd.query_devices(sd.default.device[0])
            device_name = device_info['name']
            with sd.InputStream(samplerate=DEVICE_RATE,
                                channels=1,
                                dtype='float32',
                                device=DEVICE_INDEX,
                                callback=audio_callback):
                print(f"[AUDIO] Using device: {device_name} (index {DEVICE_INDEX if DEVICE_INDEX else 'default'}) @ {DEVICE_RATE} Hz → {VOSK_RATE} Hz")
                while True: sd.sleep(500)
        except Exception as e:
            print(f"[AUDIO ERROR] Failed to start audio input: {e}")
            print("[AUDIO] Listing available devices...")
            list_audio_devices()
            raise
    threading.Thread(target=_runner, daemon=True).start()

# List devices on startup
list_audio_devices()
# Always start audio thread for Vosk (needed for offline mode)
# Google STT will use its own microphone handling when online
if rec:
    start_audio_thread()

def listen_once(timeout=6, phrase_time_limit=10):
    """Listen for voice input - automatically uses Google STT if online, Vosk if offline"""
    print("[STATUS] Listening… 🎧")
    marty_react("listen")
    
    # Check internet connectivity and choose STT method
    has_internet = check_internet_connection(timeout=2)
    use_google = has_internet and google_recognizer
    
    if use_google:
        # Use Google Speech Recognition (more accurate, requires internet)
        try:
            with sr.Microphone() as source:
                print("   [Google STT] Adjusting for ambient noise...")
                google_recognizer.adjust_for_ambient_noise(source, duration=0.5)
                print("   [Google STT] Say something...")
                audio = google_recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                text = google_recognizer.recognize_google(audio).strip().lower()
                print(f"[STT-Google] {text}")
                marty_react("done")
                return text
        except sr.WaitTimeoutError:
            print("[STT] No speech detected")
            marty_react("done")
            return ""
        except sr.UnknownValueError:
            print("[STT] Could not understand audio")
            marty_react("done")
            return ""
        except requests.exceptions.ConnectionError:
            # Internet connection lost during recognition, fall back to Vosk
            print("[STT] Internet connection lost, switching to Vosk...")
            has_internet = False
            use_google = False
        except Exception as e:
            print(f"[STT ERROR] {e}")
            # If Google STT fails and we have Vosk, try fallback
            if rec:
                print("[STT] Falling back to Vosk...")
                has_internet = False
                use_google = False
            else:
                marty_react("done")
                return ""
    
    # Use Vosk (offline) - either no internet or Google STT failed
    if not use_google:
        if not rec:
            print("[STT ERROR] Vosk recognizer not initialized")
            marty_react("done")
            return ""
        print("   [Vosk STT] Listening (offline mode)...")
        end = time.time()+timeout
        while time.time()<end:
            try: data = audio_q.get(timeout=0.5)
            except queue.Empty: continue
            if rec.AcceptWaveform(data):
                txt=json.loads(rec.Result()).get("text","").strip().lower()
                if txt:
                    print(f"[STT-Vosk] {txt}")
                    marty_react("done")
                    return txt
        txt=json.loads(rec.FinalResult()).get("text","").strip().lower()
        if txt: print(f"[STT-Vosk-final] {txt}")
        marty_react("done")
        return txt

# ---------- Marty setup ----------
marty=None
if MARTY_AVAILABLE:
    try:
        marty=Marty("wifi", MARTY_HOST)
        if not marty:
            raise RuntimeError("Marty() returned None")
        # Test connection by calling a simple method
        try:
            if not MARTY_STANDBY:
                marty.eyes("excited")
                marty.wave("left")
            print("[MARTY] Connection test successful.")
        except Exception as e:
            print(f"[MARTY] Connection test failed: {e}")
            marty = None
        # Make Marty stand straight on startup
        try:
            if not MARTY_STANDBY:
                # Try to reset/stand straight - common methods in Marty API
                if hasattr(marty, 'stand_straight'):
                    marty.stand_straight()
                elif hasattr(marty, 'reset'):
                    marty.reset()
                elif hasattr(marty, 'enable_safeties'):
                    marty.enable_safeties()
                elif hasattr(marty, 'stop'):
                    marty.stop()
                # Set joints to neutral position if available
                if hasattr(marty, 'set_joint'):
                    # Set all joints to neutral/straight position
                    try:
                        marty.set_joint(0, 0, 1000)
                        marty.set_joint(1, 0, 1000)
                        marty.set_joint(2, 0, 1000)
                        marty.set_joint(3, 0, 1000)
                        marty.set_joint(4, 0, 1000)
                        marty.set_joint(5, 0, 1000)
                    except:
                        pass
                print("[MARTY] Standing straight...")
                time.sleep(1)
        except Exception as e:
            print(f"[MARTY] Could not reset position: {e}")
        
        # Startup greeting sequence
        if not MARTY_STANDBY:
            marty.eyes("excited")
            marty.disco_color("green")
            marty.wave("left")
            time.sleep(0.5)
            marty.eyes("normal")
            marty.disco_color("white")
        print("🤖 Marty connected and standing straight.")
    except Exception as e:
        print("⚠️ Marty not connected:", e)
        marty=None

def ensure_marty_connected():
    """Ensure Marty is connected and ready"""
    global marty
    if not marty:
        print(f"[MARTY SIM] Not connected")
        return False
    return True

def is_marty_standby():
    return MARTY_STANDBY

def set_marty_standby(value: bool):
    """Enable/disable Marty standby mode (True blocks all movements)"""
    global MARTY_STANDBY
    MARTY_STANDBY = bool(value)

# ---------- Interaction busy-state helpers ----------
INTERACTION_BUSY = False

def set_busy(val: bool):
    global INTERACTION_BUSY
    INTERACTION_BUSY = bool(val)

def is_busy() -> bool:
    return INTERACTION_BUSY

def marty_safe_wave(side="left"):
    global marty
    if is_marty_standby():
        return
    marty.wave(side)

def marty_safe_dance():
    global marty
    if is_marty_standby():
        return
    marty.dance()

def marty_safe_celebrate():
    global marty
    if is_marty_standby():
        return
    marty.celebrate()

def marty_safe_walk(steps=2):
    global marty
    if is_marty_standby():
        return
    marty.walk(steps)

def marty_safe_eyes(pose: str):
    global marty
    if is_marty_standby():
        return
    marty.eyes(pose)

def marty_safe_disco_effect(cycles: int = 6, delay: float = 0.1):
    global marty
    if is_marty_standby():
        return
    try:
        palette = ["red", "yellow", "green", "cyan", "blue", "purple", "orange", "white"]
        for i in range(cycles):
            marty.disco_color(palette[i % len(palette)])
            time.sleep(delay)
    except:
        pass

def marty_react(emotion, intensity="normal"):
    """Make Marty react with appropriate gestures and expressions for elderly users"""
    global marty
    if not ensure_marty_connected():
        return
    
    try:
        if emotion == "greeting":
            marty_safe_eyes("excited")
            marty.disco_color("green")
            marty_safe_wave("left")  # Wave hello at start
            time.sleep(0.5)
        elif emotion == "happy":
            marty_safe_eyes("excited")
            marty.disco_color("yellow")
            # marty.wiggle() - not available in v2
        elif emotion == "thinking":
            marty_safe_eyes("normal")
            marty.disco_color("blue")
            # marty.lean("forward") - not available in v2
        elif emotion == "error":
            marty_safe_eyes("angry")
            marty.disco_color("red")
            # marty.shake_head() - not available in v2
        elif emotion == "success":
            marty_safe_eyes("excited")
            marty.disco_color("green")
            if intensity == "high":
                marty_safe_celebrate()
                # marty.cheer() - not available in v2
        elif emotion == "encouraging":
            marty_safe_eyes("excited")
            marty.disco_color("orange")
            # marty.nod() - not available in v2
        elif emotion == "confused":
            marty_safe_eyes("normal")
            marty.disco_color("purple")
            # marty.scratch_head() - not available in v2
        elif emotion == "listen":
            marty_safe_eyes("wide")
            marty.disco_color("yellow")
            # marty.lean("forward") - not available in v2
        elif emotion == "speak":
            marty_safe_eyes("excited")
            marty.disco_color("green")
        elif emotion == "wake":
            marty_safe_eyes("excited")
            marty.disco_color("blue")
            marty_safe_wave("left")  # Enthusiastic wake greeting
        elif emotion == "done":
            marty_safe_eyes("normal")
            marty.disco_color("off")
        elif emotion == "idle":
            marty_safe_eyes("normal")
            marty.disco_color("white")
        elif emotion == "goodbye":
            marty_safe_eyes("normal")
            marty.disco_color("blue")
            marty_safe_wave("left")  # Wave goodbye at end
            time.sleep(1)
        elif emotion == "reminder":
            marty_safe_eyes("wide")
            marty.disco_color("orange")
            # marty.raise_arm("both") - not available in v2, use wave instead
            marty_safe_wave("left")
            time.sleep(0.5)
        elif emotion == "reminder_1h":
            marty_safe_eyes("wide")
            marty.disco_color("purple")
            marty_safe_wave("left")
            # marty.lean("forward") - not available in v2
        elif emotion == "reminder_20m":
            marty_safe_eyes("wide")
            marty.disco_color("red")
            marty_safe_wave("left")
            # marty.wiggle() - not available in v2
        elif emotion == "reminder_5m":
            marty_safe_eyes("excited")
            marty.disco_color("red")
            marty_safe_wave("left")
            marty_safe_dance()  # More urgent for 5min reminder
        elif emotion == "celebration":
            marty_safe_eyes("excited")
            marty_safe_disco_effect()
            marty_safe_celebrate()
            # marty.cheer() - not available in v2
            # marty.wiggle() - not available in v2
        elif emotion == "process":
            marty_safe_eyes("normal")
            marty.disco_color("blue")
        elif emotion == "attentive":
            marty_safe_eyes("wide")
            marty.disco_color("cyan")
        elif emotion == "completed":
            marty_safe_eyes("normal")
            marty.disco_color("off")
        elif emotion == "demo_ready":
            marty_safe_eyes("excited")
            marty_safe_disco_effect()
            marty_safe_celebrate()
            marty_safe_wave("left")
            # marty.cheer() - not available in v2
    except Exception as e:
        print(f"[MARTY] Reaction error: {e}")
# ---------- Direct Marty Control Functions ----------
def marty_stand_straight():
    """Make Marty stand straight/upright"""
    global marty
    if not ensure_marty_connected():
        speak("Marty is not connected.")
        return False
    if is_marty_standby():
        speak("Marty is in standby. Movement is disabled.")
        return False
    try:
        marty.eyes("normal")
        marty_safe_wave("left")
        if hasattr(marty, 'stand_straight'):
            marty.stand_straight()
        elif hasattr(marty, 'reset'):
            marty.reset()
        elif hasattr(marty, 'enable_safeties'):
            marty.enable_safeties()
        elif hasattr(marty, 'stop'):
            marty.stop()
        if hasattr(marty, 'set_joint'):
            try:
                for joint in range(6):
                    marty.set_joint(joint, 0, 1000)
            except:
                pass
        speak("Standing straight now.")
        marty.eyes("normal")
        marty.disco_color("white")
        return True
    except Exception as e:
        speak(f"Could not stand straight: {e}")
        return False

def marty_dance_command(duration=2000):
    """Make Marty dance"""
    global marty
    if not ensure_marty_connected():
        speak("Marty is not connected.")
        return False
    if is_marty_standby():
        speak("Marty is in standby. Movement is disabled.")
        return False
    try:
        marty.eyes("excited")
        marty.disco_color("yellow")
        marty_safe_dance()
        speak("Dancing!")
        return True
    except Exception as e:
        speak(f"Could not dance: {e}")
        return False

def marty_walk_command(steps=2):
    """Make Marty walk forward"""
    global marty
    if not ensure_marty_connected():
        speak("Marty is not connected.")
        return False
    if is_marty_standby():
        speak("Marty is in standby. Movement is disabled.")
        return False
    try:
        marty.eyes("excited")
        marty.disco_color("green")
        marty_safe_walk(steps)
        speak(f"Walking {steps} steps forward.")
        return True
    except Exception as e:
        speak(f"Could not walk: {e}")
        return False

def marty_slide_command(direction="left", distance=2):
    """Make Marty slide sideways"""
    speak("Sorry, sliding sideways is not supported on this Marty robot.")
    return False

def marty_wave_command():
    """Make Marty wave"""
    global marty
    if not ensure_marty_connected():
        speak("Marty is not connected.")
        return False
    if is_marty_standby():
        speak("Marty is in standby. Movement is disabled.")
        return False
    try:
        marty.eyes("excited")
        marty.disco_color("blue")
        marty_safe_wave("left")
        speak("Waving hello!")
        return True
    except Exception as e:
        speak(f"Could not wave: {e}")
        return False

def marty_nod_command():
    """Make Marty nod"""
    speak("Sorry, nodding is not supported on this Marty robot.")
    return False

def marty_change_color(color="white"):
    """Change Marty's LED color"""
    global marty
    if not ensure_marty_connected():
        speak("Marty is not connected.")
        return False
    try:
        valid_colors = ["red", "green", "blue", "yellow", "orange", "purple", "white", "off"]
        color_lower = color.lower()
        if color_lower in valid_colors:
            marty.disco_color(color_lower)
            speak(f"Color changed to {color}.")
            return True
        else:
            speak(f"Color must be one of: {', '.join(valid_colors)}")
            return False
    except Exception as e:
        speak(f"Could not change color: {e}")
        return False

def parse_marty_command(text):
    """Parse voice command for Marty actions"""
    text_lower = text.lower()
    
    # Stand straight
    if any(phrase in text_lower for phrase in ["stand straight", "stand up", "straighten up", "reset position"]):
        return "stand_straight", {}
    
    # Dance with duration extraction
    if any(phrase in text_lower for phrase in ["dance", "do a dance", "dance for me"]):
        duration = 2000  # default 2 seconds
        
        # Extract numeric duration (minutes or seconds)
        import re
        # Look for "X minutes" or "X seconds"
        minute_match = re.search(r'(\d+)\s*minutes?', text_lower)
        second_match = re.search(r'(\d+)\s*seconds?', text_lower)
        
        if minute_match:
            minutes = int(minute_match.group(1))
            duration = minutes * 60 * 1000  # convert to milliseconds
        elif second_match:
            seconds = int(second_match.group(1))
            duration = seconds * 1000
        elif "long" in text_lower or "longer" in text_lower:
            duration = 3000
        elif "short" in text_lower or "quick" in text_lower:
            duration = 1000
        
        return "dance", {"duration": duration}
    
    # Walk
    if any(phrase in text_lower for phrase in ["walk", "move forward", "go forward", "step forward"]):
        steps = 2
        # Try to extract number of steps
        import re
        step_match = re.search(r'(\d+)\s*steps?', text_lower)
        if step_match:
            steps = int(step_match.group(1))
        elif "one" in text_lower or "a" in text_lower:
            steps = 1
        elif "three" in text_lower:
            steps = 3
        elif "four" in text_lower:
            steps = 4
        return "walk", {"steps": steps}
    
    # Slide
    if any(phrase in text_lower for phrase in ["slide", "move sideways", "shift"]):
        direction = "left"
        if "right" in text_lower:
            direction = "right"
        distance = 2
        return "slide", {"direction": direction, "distance": distance}
    
    # Wave
    if any(phrase in text_lower for phrase in ["wave", "say hello", "greet"]):
        return "wave", {}
    
    # Nod
    if any(phrase in text_lower for phrase in ["nod", "nod your head", "yes"]):
        return "nod", {}
    
    # Change color
    if any(phrase in text_lower for phrase in ["change color", "set color", "color", "led", "light"]):
        color = "white"
        colors = ["red", "green", "blue", "yellow", "orange", "purple", "white", "off"]
        for c in colors:
            if c in text_lower:
                color = c
                break
        return "change_color", {"color": color}
    
    return None, {}

# ---------- Database Setup ----------
def init_db():
    """Initialize SQLite database for reminders"""
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS reminders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        run_time TEXT NOT NULL,
        google_event_id TEXT,
        recurrence TEXT,
        status TEXT DEFAULT 'scheduled'
    )''')
    conn.commit()
    conn.close()

# Initialize database
init_db()

# ---------- Scheduling Functions ----------
def fire_reminder(rid):
    conn=sqlite3.connect(DB_PATH)
    c=conn.cursor(); c.execute("SELECT title FROM reminders WHERE id=?",(rid,))
    r=c.fetchone(); conn.close()
    if not r: return
    title=r[0]
    # If user is currently interacting, defer gentle follow-up by 2 minutes to avoid overlap
    if is_busy():
        print(f"[REMINDER DEFERRAL] Busy; deferring '{title}' by 2 minutes")
        new=datetime.now(timezone.utc)+timedelta(minutes=2)
        conn=sqlite3.connect(DB_PATH)
        conn.execute("UPDATE reminders SET run_time=? WHERE id=?",(new.isoformat(),rid))
        conn.commit(); conn.close()
        try:
            sched.remove_job(f"rem_{rid}")
        except:
            pass
        sched.add_job(lambda:fire_reminder(rid),'date',run_date=new,id=f"rem_{rid}")
        return
    # Standby: voice-only reminder and optional gentle auto-snooze, no movement or interaction
    if is_marty_standby():
        speak(f"Reminder: {title} is due now.", wait=True)
        # Optional: gentle auto follow-up in 10 minutes to avoid missing tasks entirely
        new=datetime.now(timezone.utc)+timedelta(minutes=10)
        conn=sqlite3.connect(DB_PATH)
        conn.execute("UPDATE reminders SET run_time=? WHERE id=?",(new.isoformat(),rid))
        conn.commit(); conn.close()
        try:
            sched.remove_job(f"rem_{rid}")
        except:
            pass
        sched.add_job(lambda:fire_reminder(rid),'date',run_date=new,id=f"rem_{rid}")
        return
    # Active mode: full interactive flow
    marty_react("reminder")
    speak(f"Hello! This is your reminder about {title}.", wait=False); 
    time.sleep(1)
    speak("Have you had a chance to complete this?", wait=False)
    marty_react("listen")
    ans=listen_once(8)
    ans_l = (ans or "").lower()
    completion_phrases = [
        "yes", "done", "yeah", "i did", "finished", "completed",
        "i have taken", "i've taken", "i took", "have took", "took my pills",
        "i took my pills", "already took", "already taken", "i had my pills",
        "pills taken", "medication taken", "medicine taken", "i did it"
    ]
    if any(phrase in ans_l for phrase in completion_phrases):
        conn=sqlite3.connect(DB_PATH)
        conn.execute("UPDATE reminders SET status='done' WHERE id=?",(rid,))
        conn.commit(); conn.close()
        if not is_marty_standby():
            marty_react("celebration")  # Enhanced celebration for completion
        speak("Wonderful! You're doing great at staying on top of things!", wait=False)
        time.sleep(0.5)
        speak("I'm so proud of you for completing that task!", wait=False)
        if not is_marty_standby():
            marty_react("encouraging")
    else:
        speak("No worries. I'll check back with you in 10 minutes.", wait=False)
        if not is_marty_standby():
            marty_react("encouraging")
        new=datetime.now(timezone.utc)+timedelta(minutes=10)
        conn=sqlite3.connect(DB_PATH)
        conn.execute("UPDATE reminders SET run_time=? WHERE id=?",(new.isoformat(),rid))
        conn.commit(); conn.close()
        sched.add_job(lambda:fire_reminder(rid),'date',run_date=new)

def schedule_with_recurrence(rid,title,dt,rec):
    jobid=f"rem_{rid}"
    try: sched.remove_job(jobid)
    except: pass
    def job(): fire_reminder(rid)
    t=rec.get('type') if rec else None; h,m=dt.hour,dt.minute
    if not rec: sched.add_job(job,'date',run_date=dt,id=jobid); return
    if t=='daily': sched.add_job(job,'cron',hour=h,minute=m,id=jobid)
    elif t=='weekly': sched.add_job(job,'cron',day_of_week=','.join(rec.get('days',['mon'])),hour=h,minute=m,id=jobid)
    elif t=='monthly': sched.add_job(job,'cron',day=rec.get('day',dt.day),hour=h,minute=m,id=jobid)
    elif t=='interval':
        kw={k:v for k,v in rec.items() if k in ['minutes','hours','days','weeks']}
        if kw:
            sched.add_job(job,'interval',**kw,id=jobid,start_date=dt)
        else:
            sched.add_job(job,'date',run_date=dt,id=jobid)
    else: sched.add_job(job,'date',run_date=dt,id=jobid)

# ---------- Time Parsing ----------
def parse_time_and_recurrence(phrase):
    phrase=phrase.lower()
    # Get timezone-aware current time
    now = datetime.now(timezone.utc)
    m=re.search(r'every\s+(\d+)\s*(minute|hour|day|week)s?',phrase)
    if m:
        n=int(m.group(1)); u=m.group(2)
        dt=now+timedelta(**{u+'s':n})
        return dt,{'type':'interval',u+'s':n}
    
    # FALLBACK: Detect ambiguous duration formats like "0:30", "1:00" and convert to relative time
    # This handles cases where LLM outputs duration format instead of natural language
    duration_match = re.match(r'^(\d+):(\d+)$', phrase.strip())
    if duration_match:
        hours = int(duration_match.group(1))
        minutes = int(duration_match.group(2))
        total_minutes = hours * 60 + minutes
        if total_minutes > 0:
            # Convert to relative time (from now)
            dt = now + timedelta(minutes=total_minutes)
            print(f"[TIME PARSE] Converted duration '{phrase}' to {total_minutes} minutes from now → {dt.strftime('%I:%M %p')}")
            return dt, None
    
    # Use dateparser for natural language
    dt = dateparser.parse(phrase, settings={'TIMEZONE': 'UTC', 'RETURN_AS_TIMEZONE_AWARE': True})
    if dt:
        # If parsed time is in the past, assume it's for tomorrow
        if dt < now:
            dt = dt + timedelta(days=1)
        return dt, None
    
    raise ValueError(f"Could not parse time: {phrase}")

# ---------- Google Calendar Functions ----------
def get_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            # Look for client_secret file
            client_secret_files = [f for f in os.listdir(".") if f.startswith("client_secret_") and f.endswith(".json")]
            if not client_secret_files:
                raise FileNotFoundError("No client_secret_*.json file found. Please download from Google Cloud Console.")
            client_secret_file = client_secret_files[0]
            flow = InstalledAppFlow.from_client_secrets_file(client_secret_file, SCOPES)
            creds = flow.run_local_server(port=0)
        open("token.json", "w").write(creds.to_json())
    return build("calendar", "v3", credentials=creds)

def create_event(title, when):
    try:
        svc=get_service()
        # Ensure timezone-aware datetime
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        
        # Convert to local timezone for Google Calendar
        import pytz
        local_tz = pytz.timezone('UTC')  # You can change this to user's timezone
        local_when = when.astimezone(local_tz)
        
        start = local_when.isoformat()
        end = (local_when + timedelta(minutes=30)).isoformat()
        
        ev = {
            "summary": title,
            "start": {"dateTime": start, "timeZone": str(local_tz)},
            "end": {"dateTime": end, "timeZone": str(local_tz)},
            "description": "Created by Marty Assistant",
            "reminders": {
                "useDefault": False,
                "overrides": [
                    {"method": "popup", "minutes": 10},
                    {"method": "popup", "minutes": 5}
                ]
            }
        }
        
        e = svc.events().insert(calendarId="primary", body=ev).execute()
        event_id = e.get("id")
        print(f"[GOOGLE CALENDAR] Created event '{title}' with ID: {event_id}")
        return event_id
    except Exception as e:
        print(f"[GOOGLE CALENDAR] Error creating event: {e}")
        return None

def list_events_today():
    try:
        svc=get_service()
        now=datetime.now(timezone.utc)
        end=now+timedelta(days=1)
        # Format as RFC3339 without microseconds to avoid encoding issues
        time_min = now.strftime('%Y-%m-%dT%H:%M:%S') + 'Z'
        time_max = end.strftime('%Y-%m-%dT%H:%M:%S') + 'Z'
        items=svc.events().list(calendarId="primary",timeMin=time_min,timeMax=time_max,
                               maxResults=10,singleEvents=True,orderBy="startTime").execute().get("items",[])
        events=[]
        for item in items:
            start=item["start"].get("dateTime",item["start"].get("date"))
            dt=dateparser.parse(start)
            if dt: events.append((item.get("summary","Event"),dt.strftime("%I:%M %p")))
        return events
    except Exception as e:
        print(f"Calendar error: {e}")
        return []

# ---------- Calendar polling for proactive reminders ----------
# RESEARCH FEATURE: Proactive schedule adherence support
# Checks Google Calendar every loop and provides voice+gesture reminders
# at 1 hour and 20 minutes before events (screenless, embodied interaction)
reminder_status = {}  # Track which events we've already reminded about

def poll_calendar_and_remind():
    """Proactively check calendar and remind about upcoming events (1h and 20m before)
    This supports the research goal of improving schedule adherence through
    multimodal (voice + gesture) screenless reminders for elderly users."""
    try:
        svc = get_service()
        now = datetime.now(timezone.utc)
        end = now + timedelta(hours=2)
        # Format as RFC3339 without microseconds
        time_min = now.strftime('%Y-%m-%dT%H:%M:%S') + 'Z'
        time_max = end.strftime('%Y-%m-%dT%H:%M:%S') + 'Z'
        items = svc.events().list(calendarId="primary", timeMin=time_min, timeMax=time_max,
                                maxResults=10, singleEvents=True, orderBy="startTime").execute().get("items",[])
        
        for event in items:
            event_id = event.get('id')
            start_str = event["start"].get("dateTime", event["start"].get("date"))
            event_time = dateparser.parse(start_str)
            if not event_time or not event_id:
                continue
            if event_time.tzinfo is None:
                event_time = event_time.replace(tzinfo=timezone.utc)
            
            delta_seconds = (event_time - now).total_seconds()
            summary = event.get("summary", "Event")
            
            reminder_key_1h = f"{event_id}_1h"
            reminder_key_20m = f"{event_id}_20m"
            
            # Remind ~1 hour before: trigger once when <= 60 min and > 21 min remaining
            # This wider window ensures we don't miss reminders while in standby
            if (1260 < delta_seconds <= 3600) and reminder_key_1h not in reminder_status:
                # If busy, skip and try again in the next loop without marking delivered
                if not is_busy():
                    if not is_marty_standby():
                        marty_react("reminder_1h")
                        speak(f"Hello! Just a friendly reminder that you have {summary} in about an hour.")
                        marty_react("encouraging")
                    else:
                        speak(f"Reminder: {summary} in about one hour.", wait=True)
                    reminder_status[reminder_key_1h] = True
            
            # Remind ~20 minutes before: trigger once when <= 20 min and > 6 min remaining
            elif (360 < delta_seconds <= 1200) and reminder_key_20m not in reminder_status:
                if not is_busy():
                    if not is_marty_standby():
                        marty_react("reminder_20m")
                        speak(f"Hi there! Your {summary} is coming up in about 20 minutes. Just wanted to let you know!")
                        marty_react("encouraging")
                    else:
                        speak(f"Reminder: {summary} in about twenty minutes.", wait=True)
                    reminder_status[reminder_key_20m] = True
            
            # NEW: Remind ~5 minutes before: trigger once when <= 5 min remaining
            reminder_key_5m = f"{event_id}_5m"
            if (delta_seconds <= 300) and reminder_key_5m not in reminder_status:
                if not is_busy():
                    if not is_marty_standby():
                        marty_react("reminder_5m")
                        speak(f"Attention! Your {summary} is starting in just 5 minutes. Time to get ready!")
                        marty_react("encouraging")
                    else:
                        speak(f"Reminder: {summary} in five minutes.", wait=True)
                    reminder_status[reminder_key_5m] = True
    except Exception as e:
        print(f"[CALENDAR POLL] Error: {e}")

# ---------- LLaMA / Ollama ----------
def ask_llama(prompt, system_msg=None):
    """Query Ollama using chat API (more reliable than generate endpoint)"""
    print("[STATUS] Processing (Ollama)… 🤖")
    marty_react("process")
    
    for attempt in range(2):  # Retry once on failure
        try:
            messages = []
            if system_msg:
                messages.append({"role": "system", "content": system_msg})
            messages.append({"role": "user", "content": prompt})
            
            payload = {
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "num_predict": 150
                }
            }
            
            r=requests.post(OLLAMA_URL,json=payload,timeout=60)
            if r.status_code==500:
                error_data = r.text
                try:
                    error_json = r.json()
                    error_msg = error_json.get("error", r.text)
                except:
                    error_msg = r.text
                
                if "memory" in error_msg.lower() or "gpu" in error_msg.lower():
                    print("❌ Ollama Memory Error:", error_msg)
                    speak("I need more memory. Please use a smaller model like llama3:8b or free up system memory.")
                    return ""
                else:
                    if attempt < 1:  # Only retry once
                        print("⚠️ Ollama 500 — retrying…"); time.sleep(2); continue
                    else:
                        print("❌ Ollama 500 — failed after retry")
                        return ""
            if r.status_code == 404:
                print(f"❌ Ollama 404 - Model '{OLLAMA_MODEL}' not found.")
                print(f"   Try: ollama pull {OLLAMA_MODEL}")
                print(f"   Or try without :latest tag: llama3.2")
                speak(f"Model {OLLAMA_MODEL} not found. Please install it first.")
                return ""
            if r.status_code != 200:
                r.raise_for_status()
            data=r.json()
            # Chat API returns {"message": {"content": "..."}, "done": true, ...}
            if "message" in data:
                reply = data["message"].get("content", "")
            elif "response" in data:
                # Fallback for generate API format
                reply = data.get("response", "")
            else:
                reply = ""
            if not reply:
                print("⚠️ Empty response from Ollama")
            print("[OLLAMA]", reply[:150])
            return reply  # Return immediately on success, don't retry
        except requests.exceptions.ConnectionError:
            print("❌ Ollama not reachable."); speak("I can't reach my brain. Please start Ollama.")
            return ""
        except requests.exceptions.HTTPError as e:
            error_response = getattr(e.response, 'text', str(e)) if hasattr(e, 'response') else str(e)
            status_code = getattr(e.response, 'status_code', None) if hasattr(e, 'response') else None
            if status_code == 404:
                print(f"❌ Ollama 404 - Model '{OLLAMA_MODEL}' not found or endpoint wrong.")
                print(f"   URL: {OLLAMA_URL}")
                print(f"   Try: ollama pull {OLLAMA_MODEL}")
                speak(f"Model {OLLAMA_MODEL} not found. Please install it first.")
            else:
                print(f"❌ Ollama HTTP Error {status_code}: {error_response[:200]}")
                speak("I had trouble understanding that.")
            return ""
        except Exception as e:
            print(f"❌ Ollama error: {type(e).__name__}: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"   Response: {e.response.text[:200]}")
            speak("My thinking engine had trouble.")
            return ""
    print("❌ Ollama failed after retry."); speak("I had trouble understanding that."); return ""

def parse_llama(txt):
    """Parse LLM response to extract JSON intent and reply text"""
    # Try to find JSON in the response
    m=re.search(r"(\{[\s\S]*?\})",txt)
    intent={}; reply=txt
    
    if m:
        json_str = m.group(1)
        try:
            intent=json.loads(json_str)
            print(f"[PARSE DEBUG] Found JSON: {json_str}")
        except json.JSONDecodeError as e:
            print(f"[PARSE DEBUG] JSON parse error: {e}")
            print(f"[PARSE DEBUG] Raw JSON: {json_str}")
            # Try to fix common JSON issues
            try:
                # Fix unquoted keys and values
                fixed_json = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)(\s*:)', r'\1"\2"\3', json_str)
                fixed_json = re.sub(r'(:\s*)([a-zA-Z_][a-zA-Z0-9_\s]*)(\s*[,}])', r'\1"\2"\3', fixed_json)
                intent = json.loads(fixed_json)
                print(f"[PARSE DEBUG] Fixed JSON worked: {fixed_json}")
            except:
                print(f"[PARSE DEBUG] Could not fix JSON, using empty intent")
                pass
        reply=txt[m.end():].strip()
    else:
        print(f"[PARSE DEBUG] No JSON found in: {txt[:100]}...")
    
    return intent,reply

# ---------- Conversation Context & Memory ----------
conversation_context = {
    'last_intent': None,
    'last_title': None,
    'waiting_for': None,  # 'time', 'confirmation', None
    'last_command': None,
    'timestamp': None
}

# Conversation memory for natural flow
conversation_memory = {
    'user_name': None,
    'recent_topics': [],  # Last 5 topics discussed
    'user_preferences': {},  # Learned preferences
    'interaction_count': 0,
    'last_greeting_time': None,
    'mood_context': 'neutral',  # happy, sad, neutral, excited
    'current_session_topics': [],
    'user_health_mentions': [],  # Track medication, appointments, etc.
}

def reset_context():
    """Reset conversation context after timeout or completion"""
    global conversation_context
    conversation_context = {
        'last_intent': None,
        'last_title': None,
        'waiting_for': None,
        'last_command': None,
        'timestamp': None
    }
    # Keep conversation memory persistent - only clear current session topics
    conversation_memory['current_session_topics'] = []
    
def save_conversation_memory():
    """Save conversation memory to file for persistence"""
    try:
        import json
        with open('conversation_memory.json', 'w') as f:
            json.dump(conversation_memory, f)
    except Exception as e:
        print(f"[MEMORY] Could not save: {e}")

def load_conversation_memory():
    """Load conversation memory from file"""
    global conversation_memory
    try:
        import json
        with open('conversation_memory.json', 'r') as f:
            loaded_memory = json.load(f)
            # Merge with defaults to handle new fields
            for key, value in loaded_memory.items():
                if key in conversation_memory:
                    conversation_memory[key] = value
        print(f"[MEMORY] Loaded conversation history: {conversation_memory['interaction_count']} interactions")
    except FileNotFoundError:
        print("[MEMORY] No previous conversation history found - starting fresh")
    except Exception as e:
        print(f"[MEMORY] Could not load: {e}")

def update_context(intent=None, title=None, waiting_for=None, command=None):
    """Update conversation context"""
    global conversation_context, conversation_memory
    if intent is not None:
        conversation_context['last_intent'] = intent
    if title is not None:
        conversation_context['last_title'] = title
    if waiting_for is not None:
        conversation_context['waiting_for'] = waiting_for
    if command is not None:
        conversation_context['last_command'] = command
        # Update memory with new topics
        if intent:
            conversation_memory['current_session_topics'].append(intent)
            if intent not in conversation_memory['recent_topics']:
                conversation_memory['recent_topics'].append(intent)
                # Keep only last 5 topics
                if len(conversation_memory['recent_topics']) > 5:
                    conversation_memory['recent_topics'].pop(0)
    conversation_context['timestamp'] = time.time()
    conversation_memory['interaction_count'] += 1
    
    # Save memory after each interaction
    save_conversation_memory()

def get_context():
    """Get current conversation context"""
    global conversation_context
    # Check if context is stale (>2 minutes)
    if conversation_context['timestamp'] and (time.time() - conversation_context['timestamp']) > 120:
        reset_context()
    return conversation_context

def get_contextual_system_msg():
    """Generate context-aware system message for more natural conversation"""
    base_msg = ("You are Marty, a warm and compassionate elderly-care companion robot. "
    "Your role is to help elderly users maintain their schedules and reduce loneliness. ")
    
    # Add memory context
    memory_context = ""
    if conversation_memory['recent_topics']:
        topics = ", ".join(conversation_memory['recent_topics'][-3:])  # Last 3 topics
        memory_context += f"Recent conversation topics: {topics}. "
    
    if conversation_memory['interaction_count'] > 1:
        memory_context += f"This is interaction #{conversation_memory['interaction_count']} with this user. "
    
    if conversation_memory['current_session_topics']:
        session_topics = ", ".join(conversation_memory['current_session_topics'])
        memory_context += f"In this session we've discussed: {session_topics}. "
    
    if conversation_memory['user_health_mentions']:
        health_context = ", ".join(conversation_memory['user_health_mentions'][-2:])  # Last 2 mentions
        memory_context += f"User's health reminders: {health_context}. "
    
    # Conversation flow instructions
    flow_instructions = ("CONVERSATION FLOW: ONLY reference topics from the provided memory context above. "
    "NEVER make up or invent previous conversations that aren't listed. "
    "If no previous topics are listed, treat this as a fresh conversation. "
    "Use connecting phrases like 'Speaking of...', 'By the way...', 'Also...' ONLY when referencing actual previous topics. "
    "Be conversational, not robotic, but stay factual. ")
    
    format_instructions = ("CRITICAL: Be BRIEF and FACTUAL. Do NOT make up information about appointments or events. "
    "Do NOT mention specific appointments unless you have verified data. "
    "Keep responses SHORT (1-2 sentences max). Use simple, clear language. "
    "Output JSON {intent,title,time,action} for add_event,cancel_event,read_schedule,list_reminders,general_chat,marty_control,deny. "
    "For marty_control intent, set action to: stand_straight,dance,walk,wave,change_color. "
    "For cancel_event: if user wants to cancel ALL events, set title='ALL'. "
    "TIME FORMAT RULES: Use natural language for 'time' field. Examples: 'in 30 minutes', 'tomorrow at 3pm', 'next Monday 2pm'. "
    "NEVER use duration format like '0:30' or '1:00' - always use 'in X minutes/hours' for relative times. "
    "After JSON, provide a brief, kind reply that references our conversation history when appropriate.")
    
    full_msg = base_msg + memory_context + flow_instructions + format_instructions
    
    # Debug: Show what context is being provided
    if memory_context.strip():
        print(f"[MEMORY CONTEXT] {memory_context.strip()}")
    else:
        print("[MEMORY CONTEXT] No previous context - fresh conversation")
    
    # Also show current memory state for debugging
    print(f"[MEMORY DEBUG] Interaction count: {conversation_memory['interaction_count']}")
    print(f"[MEMORY DEBUG] Recent topics: {conversation_memory['recent_topics']}")
    print(f"[MEMORY DEBUG] Session topics: {conversation_memory['current_session_topics']}")
    
    return full_msg

# ---------- Command handling ----------
SYSTEM_MSG=("You are Marty, a warm and compassionate elderly-care companion robot. "
"Your role is to help elderly users maintain their schedules and reduce loneliness. "
"CRITICAL: Be BRIEF and FACTUAL. Do NOT make up information about appointments or events. "
"Do NOT mention specific appointments unless you have verified data. "
"Keep responses SHORT (1-2 sentences max). Use simple, clear language. "
"Output JSON {intent,title,time,action} for add_event,cancel_event,read_schedule,list_reminders,general_chat,marty_control,deny. "
"For marty_control intent, set action to: stand_straight,dance,walk,wave,change_color. "
"For cancel_event: if user wants to cancel ALL events, set title='ALL'. "
"TIME FORMAT RULES: Use natural language for 'time' field. Examples: 'in 30 minutes', 'tomorrow at 3pm', 'next Monday 2pm'. "
"NEVER use duration format like '0:30' or '1:00' - always use 'in X minutes/hours' for relative times. "
"After JSON, provide a brief, kind reply that references our conversation history when appropriate.")

def handle_command(txt):
    # Check conversation context first
    ctx = get_context()
    
    # If waiting for time and user provides time-like input, use context
    if ctx['waiting_for'] == 'time':
        # Try to parse as time directly
        try:
            dt, rec = parse_time_and_recurrence(txt)
            # Successfully parsed time - use previous context
            title = ctx['last_title'] or 'Reminder'
            
            # Create the event
            has_auth = os.path.exists("token.json")
            if not has_auth:
                try:
                    has_auth = any(f.startswith("client_secret_") and f.endswith(".json") for f in os.listdir(".") if os.path.isfile(f))
                except:
                    has_auth = False
            geid = create_event(title, dt) if has_auth else None
            conn = sqlite3.connect(DB_PATH)
            conn.execute("INSERT INTO reminders(title,run_time,google_event_id,recurrence)"
                        " VALUES(?,?,?,?)", (title, dt.isoformat(), geid, json.dumps(rec) if rec else None))
            rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.commit(); conn.close()
            schedule_with_recurrence(rid, title, dt, rec)
            marty_react("success", intensity="high")
            speak(f"Perfect! I've scheduled {title} at {dt.strftime('%I:%M %p')}. I'll remind you before it starts so you don't miss it.")
            marty_react("encouraging")
            reset_context()  # Clear context after successful completion
            return
        except:
            # Couldn't parse as time - continue with normal processing
            pass
    
    # Use contextual system message for better conversation flow
    contextual_msg = get_contextual_system_msg()
    ll = ask_llama(f"{contextual_msg}\nUser: {txt}\nJSON:", system_msg=contextual_msg)
    intent, reply = parse_llama(ll)
    it = intent.get('intent', ''); title = intent.get('title', ''); t = intent.get('time', '')
    # Normalize fields that sometimes arrive as string "None" from JSON fixer
    def _norm(val):
        if val is None:
            return ''
        if isinstance(val, str):
            s = val.strip()
            if s.lower() in ('none','null','undefined','n/a'):
                return ''
            return s
        return str(val)
    title = _norm(title)
    t = _norm(t)
    
    # Debug: Show parsed intent
    print(f"[INTENT DEBUG] intent='{it}', title='{title}', time='{t}'")
    
    # Handle specific intents
    if it == 'add_event':
        print(f"[ADD_EVENT] Processing: title='{title}', time='{t}'")
        
        # DEMO FEATURE: Auto-schedule demo in 7 minutes if demo keyword detected
        if any(word in txt.lower() for word in ['demo', 'demonstration', 'presentation', 'show']):
            title = "Marty Live Demo"
            t = "in 7 minutes"
            marty_react("demo_ready")
            speak("Exciting! I've detected this is for a demo. Scheduling it seven minutes from now for a smooth start!")
            print(f"[DEMO MODE] Auto-scheduling demo in 7 minutes")
        
        # Better title handling for appointments
        if not title or title == "New Appointment":
            if 'appointment' in txt.lower():
                title = "Appointment"
            elif 'meeting' in txt.lower():
                title = "Meeting"
            elif 'reminder' in txt.lower():
                title = "Reminder"
            else:
                title = "Event"
        
        # Validate we have required fields
        if not title:
            title = "Reminder"  # Default title
        
        if not t:
            marty_react("error")
            speak("I need to know when to remind you. What time?")
            update_context(intent='add_event', title=title, waiting_for='time', command=txt)
            return
        
        try: 
            dt, rec = parse_time_and_recurrence(t)
            print(f"[TIME_PARSE] Parsed '{t}' as {dt.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        except Exception as e:
            print(f"[TIME_PARSE] Failed to parse '{t}': {e}")
            marty_react("error")
            speak("I couldn't understand the time. Please try again.")
            # Save context and wait for time
            update_context(intent='add_event', title=title, waiting_for='time', command=txt)
            return
        
        # Check for token.json (already authenticated) or client_secret file
        has_auth = os.path.exists("token.json")
        if not has_auth:
            try:
                has_auth = any(f.startswith("client_secret_") and f.endswith(".json") for f in os.listdir(".") if os.path.isfile(f))
            except:
                has_auth = False
        
        # Create Google Calendar event if authenticated
        geid = create_event(title, dt) if has_auth else None
        conn = sqlite3.connect(DB_PATH)
        conn.execute("INSERT INTO reminders(title,run_time,google_event_id,recurrence)"
                     " VALUES(?,?,?,?)", (title, dt.isoformat(), geid, json.dumps(rec) if rec else None))
        rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit(); conn.close()
        schedule_with_recurrence(rid, title, dt, rec)
        marty_react("success", intensity="high")
        
        # Add to health mentions if it's health-related
        if any(word in title.lower() for word in ['pill', 'medication', 'medicine', 'doctor', 'appointment', 'therapy']):
            conversation_memory['user_health_mentions'].append(title)
            if len(conversation_memory['user_health_mentions']) > 5:
                conversation_memory['user_health_mentions'].pop(0)
        
        # Update context with successful event creation
        update_context(intent='add_event', title=title, command=txt)
        
        # Enhanced responses for demo and elderly users
        if 'demo' in title.lower():
            speak(f"Perfect! I've scheduled your {title} at {dt.strftime('%I:%M %p')}. This is going to be amazing!")
            speak("I'll give you reminders at 1 hour, 20 minutes, and 5 minutes before. You've got this!")
            marty_react("demo_ready")
        elif conversation_memory['interaction_count'] > 3:
            speak(f"Perfect! I've scheduled {title} at {dt.strftime('%I:%M %p')}. I'll keep track of this for you like always.")
            speak("You can count on me to remind you!")
        else:
            speak(f"Perfect! I've scheduled {title} at {dt.strftime('%I:%M %p')}. I'll remind you before it starts so you don't miss it.")
            speak("I'm here to help you stay organized!")
        marty_react("encouraging")
        reset_context()  # Clear context after success
    elif it == 'cancel_event':
        # Handle event cancellation
        if title.upper() == 'ALL' or 'all' in txt.lower():
            # Delete all reminders
            conn = sqlite3.connect(DB_PATH)
            rows = conn.execute("SELECT id FROM reminders WHERE status='scheduled'").fetchall()
            count = len(rows)
            
            # Remove from scheduler and database
            for (rid,) in rows:
                try:
                    sched.remove_job(f"rem_{rid}")
                except:
                    pass
            
            conn.execute("UPDATE reminders SET status='cancelled' WHERE status='scheduled'")
            conn.commit()
            conn.close()
            
            marty_react("success")
            if count > 0:
                speak(f"I've cancelled all {count} reminder{'s' if count != 1 else ''}. Your schedule is now clear.")
            else:
                speak("You don't have any scheduled reminders to cancel.")
            marty_react("encouraging")
        else:
            # Cancel specific event by title
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("SELECT id FROM reminders WHERE title LIKE ? AND status='scheduled'", (f"%{title}%",))
            row = c.fetchone()
            
            if row:
                rid = row[0]
                try:
                    sched.remove_job(f"rem_{rid}")
                except:
                    pass
                conn.execute("UPDATE reminders SET status='cancelled' WHERE id=?", (rid,))
                conn.commit()
                marty_react("success")
                speak(f"I've cancelled {title}. Is there anything else I can help you with?")
            else:
                marty_react("confused")
                speak(f"I couldn't find a reminder for {title}. Would you like me to list your current reminders?")
            conn.close()
        reset_context()
    elif it == 'deny':
        # Handle denial/rejection intents
        if reply:
            marty_react("speak")
            speak(reply)
        else:
            marty_react("encouraging")
            speak("I understand. Let me know if you need help with scheduling or reminders instead.")
        reset_context()
    elif it == 'read_schedule':
        marty_react("thinking")
        evs = list_events_today()
        if not evs: 
            speak("You have no events today. That gives you time to relax!")
            marty_react("encouraging")
        else:
            speak(f"You have {len(evs)} event{'s' if len(evs) > 1 else ''} today.")
            marty_react("speak")
            for e, t in evs: 
                speak(f"{e} at {t}")
                time.sleep(0.4)
            marty_react("encouraging")
            speak("I'll remind you before each one.")
        reset_context()
    elif it == 'list_reminders':
        marty_react("thinking")
        rows = sqlite3.connect(DB_PATH).execute(
            "SELECT title,run_time FROM reminders WHERE status='scheduled'").fetchall()
        if not rows: 
            speak("You're all caught up! No pending reminders.")
            marty_react("encouraging")
        else:
            speak(f"You have {len(rows)} reminder{'s' if len(rows) > 1 else ''} scheduled.")
            marty_react("speak")
            for r in rows: 
                speak(f"{r[0]} at {datetime.fromisoformat(r[1]).strftime('%I:%M %p')}")
                time.sleep(0.4)
            marty_react("encouraging")
            speak("I'm here to help you stay on track.")
        reset_context()
    elif it == 'marty_control':
        # Handle direct Marty robot control commands
        action = intent.get('action', '')
        if reply: speak(reply)
        
        # Parse command directly from text (more reliable than LLM parsing)
        parsed_action, params = parse_marty_command(txt)
        
        # Use LLM action if provided, otherwise use parsed action
        if action and action in ["stand_straight", "dance", "walk", "slide", "wave", "nod", "change_color"]:
            final_action = action
        elif parsed_action:
            final_action = parsed_action
        else:
            final_action = None
        
        # Execute the action
        if final_action == "stand_straight":
            marty_stand_straight()
        elif final_action == "dance":
            duration = params.get("duration", 2000)
            marty_dance_command(duration)
        elif final_action == "walk":
            steps = params.get("steps", 2)
            marty_walk_command(steps)
        elif final_action == "slide":
            direction = params.get("direction", "left")
            distance = params.get("distance", 2)
            marty_slide_command(direction, distance)
        elif final_action == "wave":
            marty_wave_command()
        elif final_action == "nod":
            marty_nod_command()
        elif final_action == "change_color":
            color = params.get("color", "white")
            marty_change_color(color)
        else:
            speak("I didn't understand that Marty command. Try: stand straight, dance, walk, wave, nod, or change color.")
            marty_react("confused")
        marty_react("done")
        reset_context()
    elif it == 'general_chat' or not it:
        # Update context for general chat
        update_context(intent='general_chat', command=txt)
        
        # Check for completion/celebration keywords
        completion_words = ['finished', 'completed', 'done', 'accomplished', 'succeeded', 'achieved']
        if any(word in txt.lower() for word in completion_words):
            marty_react("celebration")
            speak("That's fantastic! I'm so proud of you for completing that!")
            speak("You're doing such a wonderful job staying on top of things!")
            marty_react("encouraging")
            reset_context()
            return
        
        # For general chat or unrecognized intents, use contextual responses
        if reply:
            marty_react("happy")
            # Limit reply length for elderly users (keep it simple)
            sentences = reply.split('. ')
            if len(sentences) > 2:
                reply = '. '.join(sentences[:2]) + '.'
            speak(reply)
        else:
            # Generate contextual response
            marty_react("thinking")
            context_prompt = f"Previous topics: {', '.join(conversation_memory['recent_topics'][-2:]) if conversation_memory['recent_topics'] else 'none'}. Current session: {', '.join(conversation_memory['current_session_topics']) if conversation_memory['current_session_topics'] else 'just started'}. User said: {txt}"
            reply2 = ask_llama(context_prompt, system_msg="You are Marty, a compassionate elderly-care assistant. Reference previous conversation naturally. Keep responses to 1-2 sentences. Be warm but brief.")
            if reply2:
                marty_react("speak")
                speak(reply2)
        reset_context()
    else:
        # Update context for other intents
        update_context(intent=it, command=txt)
        
        # For other intents, speak the reply if available
        if reply:
            marty_react("speak")
            speak(reply)
        else:
            marty_react("confused")
        reset_context()
    marty_react("done")

# ---------- Boot + Main loop ----------
def reschedule_existing():
    """Reschedule existing reminders, but clean up old/missed ones first"""
    conn = sqlite3.connect(DB_PATH)
    now = datetime.now(timezone.utc)
    
    # AGGRESSIVE CLEANUP: Remove ALL old reminders (older than 2 hours)
    old_cutoff = now - timedelta(hours=2)
    old_reminders = conn.execute(
        "SELECT id,run_time,recurrence FROM reminders WHERE status='scheduled'").fetchall()
    
    cleaned_count = 0
    scheduler_cleaned = 0
    
    # First, clear ALL jobs from scheduler to prevent missed job warnings
    try:
        for job in sched.get_jobs():
            if job.id.startswith('rem_'):
                sched.remove_job(job.id)
                scheduler_cleaned += 1
    except Exception as e:
        print(f"[SCHEDULER CLEANUP] Error: {e}")
    
    if scheduler_cleaned > 0:
        print(f"[SCHEDULER CLEANUP] Removed {scheduler_cleaned} old scheduler jobs")
    
    # Clean up old database entries
    for rid, ts, rec in old_reminders:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        
        # If it's old (past due), mark as expired regardless of recurrence
        if dt < old_cutoff:
            # For recurring events, only expire if they're really old (>7 days)
            if rec and rec != 'null':
                very_old_cutoff = now - timedelta(days=7)
                if dt < very_old_cutoff:
                    conn.execute("UPDATE reminders SET status='expired' WHERE id=?", (rid,))
                    cleaned_count += 1
            else:
                # Non-recurring events: expire if >2 hours old
                conn.execute("UPDATE reminders SET status='expired' WHERE id=?", (rid,))
                cleaned_count += 1
    
    if cleaned_count > 0:
        print(f"[DATABASE CLEANUP] Marked {cleaned_count} old reminders as expired")
        conn.commit()
    
    # Now reschedule only FUTURE reminders
    rows = conn.execute(
        "SELECT id,title,run_time,recurrence FROM reminders WHERE status='scheduled'").fetchall()
    
    rescheduled_count = 0
    for rid, t, ts, rec in rows:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        
        # Only reschedule if it's in the future
        if dt > now:
            rec_dict = json.loads(rec) if rec else None
            schedule_with_recurrence(rid, t, dt, rec_dict)
            rescheduled_count += 1
    
    if rescheduled_count > 0:
        print(f"[RESCHEDULE] Rescheduled {rescheduled_count} future reminders")
    
    conn.close()

# Load conversation memory on startup
load_conversation_memory()

# Clean up and reschedule
reschedule_existing()

def check_wake_word(heard):
    """Check if wake word was detected, with fuzzy matching for common misrecognitions"""
    if not heard: return False
    heard_lower = heard.lower().strip()
    
    # Simple check: does it start with wake word? (more reliable)
    wake_word_variants = ["hey marty", "ok marty", "okay marty", "hi marty", "hello marty", "marty", "mrt", "hey mrt", "hi mrt"]
    for wake in wake_word_variants:
        if heard_lower.startswith(wake):
            return True
    
    # Exact matches anywhere in text
    if any(w in heard_lower for w in wake_word_variants):
        return True
    
    # Enhanced fuzzy matching for common misrecognitions
    words = heard_lower.split()
    marty_sounds = ["mighty", "might", "marti", "mardie", "marty", "mite", "mit", "mrt", "mart", "mort", "kmart", "smart", "heart"]
    
    for word in words:
        for sound in marty_sounds:
            # Exact match or contains the sound
            if word == sound or (len(word) >= 3 and sound in word) or (len(sound) >= 3 and word in sound):
                print(f"[WAKE DEBUG] Matched '{word}' with '{sound}'")
                return True
    
    # Special case for "kmart" -> "mrt"
    if "kmart" in heard_lower or "k mart" in heard_lower:
        print(f"[WAKE DEBUG] 'kmart' detected as wake word")
        return True
    
    return False

def demo_intro():
    marty_react("greeting")
    speak("Hello! I'm Marty, your personal assistant.")
    marty_react("demo_ready")
    speak("Hi!")

def main():
    demo_intro()
    marty_react("idle")
    speak("Say 'Hey Marty' to start.")
    # Enter standby until a wake word starts a session
    set_marty_standby(True)
    while True:
        # Poll calendar for proactive reminders
        poll_calendar_and_remind()
        
        heard=listen_once(8)
        if not heard: 
            time.sleep(0.5)
            continue
        if check_wake_word(heard):
            print(f"[WAKE] Detected wake word in: '{heard}'")
            marty_react("wake")
            # Exit standby for active session
            set_marty_standby(False)
            speak("Yes? I'm listening.")
            
            # Active session with timeout
            session_active = True
            set_busy(True)
            last_interaction = time.time()
            session_timeout = 60  # 60 seconds of inactivity
            
            # Extract command from wake phrase if present
            cmd = heard
            for wake in ["hey marty", "ok marty", "okay marty", "hi marty", "hello marty"]:
                if cmd.lower().startswith(wake):
                    cmd = cmd[len(wake):].strip()
                    break
            if cmd.lower() == "marty":
                cmd = ""
            
            while session_active:
                # Use existing command or get a new one
                if not cmd:
                    cmd = listen_once(12, phrase_time_limit=7)
                    if not cmd:
                        if time.time() - last_interaction > session_timeout:
                            speak("Session timeout. Going back to standby.")
                            # Re-enter standby on timeout
                            set_marty_standby(True)
                            marty_react("idle")
                            set_busy(False)
                            session_active = False
                            break
                        poll_calendar_and_remind()
                        time.sleep(1)
                        continue
                
                last_interaction = time.time()
                
                # Check for session end
                if any(word in cmd.lower() for word in ["over", "done", "goodbye", "stop", "exit"]):
                    speak("Okay, stopping listening now. Goodbye!")
                    marty_react("goodbye")
                    # Re-enter standby after session ends
                    set_marty_standby(True)
                    set_busy(False)
                    session_active = False
                    break
                
                # Handle the command
                if cmd:
                    handle_command(cmd)
                
                poll_calendar_and_remind()
                cmd = ""  # Clear for next round
                time.sleep(0.5)
        time.sleep(0.2)

if __name__=="__main__":
    try: 
        main()
    except KeyboardInterrupt:
        print("Exiting…")
        save_conversation_memory()
        sched.shutdown()
