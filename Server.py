import time
import os
import wave
from flask import Flask, request, send_from_directory, jsonify, abort
import sqlite3
import bcrypt
from functools import wraps
from dotenv import load_dotenv
from datetime import datetime
import noisereduce as nr
import numpy as np
from scipy.signal import butter, lfilter, find_peaks

load_dotenv()

# --- CONFIGURATION ---

# TOPIC_CONTROL = "esp32/audio/control"
# CLIENT_ID = "linux_audio_hub"

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

SAMPLE_RATE = 16000
NUM_CHANNELS = 1
BITS_PER_SAMPLE = 16

# --- AUDIO PROCESSING ---
def trim_peaks(audio, padding_time=0.25, threshold_db=-40.0, min_time=1):
    """Trims leading and trailing silence/clicks based on a dB threshold."""
    # Convert threshold in dB to linear amplitude
    # print(f'Input audio: {audio}')
    threshold = 10.0 ** (threshold_db / 20.0)
    # print(f'Threshold: {threshold}')
    padding = int(SAMPLE_RATE * padding_time)/2
    min_distance=int(SAMPLE_RATE * min_time)
    while True:
        maximums, _ = find_peaks(np.abs(audio), height=threshold, distance=min_distance)
        # print(maximums)
        if not np.any(maximums):
            break
        # Take the first prominent peak found
        peak_idx = int(maximums[0])
        start_cut = max(0, peak_idx - padding)
        end_cut = min(len(audio), peak_idx + padding)
        
        # Remove the slice containing the click/pop
        audio = np.delete(audio, np.s_[int(start_cut):int(end_cut)])
        if len(audio) == 0:
            break
    return audio

def normalize(audio, target_peak_db):
    """Peak normalization"""
    target_max = 10.0 ** (target_peak_db / 20.0)
    max_val = np.amax(np.abs(audio))
    if max_val == 0:
        return audio
    multiplier = target_max / max_val
    return audio * multiplier

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=100.0, highcut=7500.0, fs=16000, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    y = lfilter(b, a, data)
    return y

# --- HTTP SERVER ---

@app.route('/register', methods=['POST'])
def register():
    data = request.get_json(silent=True) 
    if data is None:
        print("Failed to parse JSON!")
        print("Raw Request Data:", request.get_data())
        return jsonify({"error": "Invalid JSON"}), 400
    username = data.get("username")
    password = data.get("password")
    provided_code = data.get("invite_code")

    if provided_code != os.getenv("INVITE_CODE"):
        return jsonify({"error": "Invalid or missing invite code"}), 403

    if not username or not password:
        return jsonify({"error": "Missing credentials"}), 400

    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())

    try:
        conn = sqlite3.connect('data.db')
        c = conn.cursor()
        c.execute("INSERT INTO users VALUES (?, ?)", (username, hashed.decode()))
        conn.commit()
        conn.close()
        return jsonify({"message": "User registered!"}), 201
    except sqlite3.IntegrityError:
        return jsonify({"error": "Username already exists"}), 409

def check_auth(username, password):
    # print('received user: ' + username + ', received pass: ' + password)
    conn = sqlite3.connect('data.db')
    c = conn.cursor()
    c.execute("SELECT password_hash FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()

    if row:
        return bcrypt.checkpw(password.encode(), row[0].encode())
    return False

def authenticate():
    return abort(401, description="Unauthorized")

def requires_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth = request.authorization
        if not auth or not check_auth(auth.username, auth.password):
            return authenticate()
        return f(*args, **kwargs)
    return decorated

@app.route('/verify_auth', methods=['HEAD'])
@requires_auth
def verify_auth():
    return jsonify({"status": "success", "message": "Credentials valid"}), 200

# @app.route('/list_recordings', methods=['GET'])
# @requires_auth
# def list_recordings():
#     files = sorted([f for f in os.listdir(UPLOAD_FOLDER) if f.endswith('.wav')],
#                    key=lambda x: os.path.getctime(os.path.join(UPLOAD_FOLDER, x)),
#                    reverse=True)
#     return jsonify(files)

@app.route('/list_today_recordings', methods=['GET'])
@requires_auth
def list_today_recordings():
    today = datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect('data.db')
    c = conn.cursor()
    c.execute("SELECT username, timestamp, duration FROM submissions WHERE date = ?", (today,))
    rows = c.fetchall()
    conn.close()

    results = [{"username": r[0], "timestamp": r[1], "duration": round(r[2]*1000, 0)} for r in rows]
    return jsonify(results), 200


@app.route('/get_prompt', methods=['GET'])
@requires_auth
def get_prompt():
    today = datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect('data.db')
    c = conn.cursor()
    c.execute("SELECT text FROM prompts WHERE date=?", (today,))
    row = c.fetchone()

    if not row:
        c.execute("SELECT rowid, prompt FROM potential_prompts ORDER BY RANDOM() LIMIT 1")
        random_entry = c.fetchone()

        if random_entry:
            rowid, prompt_text = random_entry
            c.execute("INSERT INTO prompts (date, text) VALUES (?, ?)", (today, prompt_text))
            c.execute("DELETE FROM potential_prompts WHERE rowid = ?", (rowid,))
            conn.commit()
            row = (prompt_text,)
        else:
            conn.close()
            return jsonify({"date": today, "prompt": "No prompts available"}), 200
    conn.close()
    return jsonify({"date": today, "prompt": row[0]}), 200

@app.route('/submit_prompt', methods=['POST'])
@requires_auth
def submit_prompt():
    data = request.get_json(silent=True)
    if data is None:
        print("Failed to parse JSON!")
        print("Raw Request Data:", request.get_data())
        return jsonify({"error": "Invalid JSON"}), 400

    prompt = data.get("prompt") if data else None

    if not prompt or not isinstance(prompt, str) or len(prompt.strip()) == 0:
        return jsonify({"error": "Prompt cannot be empty"}), 400
    
    conn = sqlite3.connect('data.db')
    c = conn.cursor()
    c.execute("INSERT INTO potential_prompts VALUES (?)", (prompt,))
    conn.commit()
    conn.close()
    return jsonify({"message": "Prompt submitted!"}), 200


@app.route('/<path:filename>', methods=['GET'])
@requires_auth
def download_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route('/upload_audio', methods=['POST'])
@requires_auth
def upload_audio():
    username = request.authorization.username
    today = datetime.now().strftime("%Y-%m-%d")
    timestamp = int(time.time())
    filename = f"audio_{username}_{timestamp}.wav"
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    
    try:
        # Read all incoming chunks into a bytearray
        raw_data = bytearray()
        while True:
            try:
                chunk = request.stream.read(4096)
                if not chunk: 
                    break
                raw_data.extend(chunk)
            except Exception as stream_err:
                print(f"[STREAM ERROR] Failed while reading chunk from ESP32: {stream_err}")
                print(f"[DEBUG] Last received partial data (last 100 bytes): {raw_data[-100:] if len(raw_data) >= 100 else raw_data}")
                raise stream_err

        # Convert bytes to a NumPy array (16-bit signed integers)
        audio_array = np.frombuffer(raw_data, dtype=np.int16)

        # normalize data to -1 to 1
        audio_float = audio_array.astype(np.float32) / 32768.0

        # remove loud noises (button clicks)
        audio_float = trim_peaks(audio_float, padding_time=0.25, threshold_db=-35, min_time=1)

        audio_float = bandpass_filter(audio_float, lowcut=100.0, highcut=3500.0, fs=SAMPLE_RATE)


        audio_float = nr.reduce_noise(
            y=audio_float,
            sr=SAMPLE_RATE,
            stationary=False,
            prop_decrease=0.75,
            n_fft=512
        )

        

        audio_float = normalize(audio_float, target_peak_db=-3.0)
        audio_array = (np.clip(audio_float, -1.0, 1.0) * 32768.0).astype(np.int16)

        # Apply loudness correction
        # try:
        #     meter = pyln.Meter(SAMPLE_RATE)
        #     loudness = meter.integrated_loudness(filtered_audio)
            
        #     if not np.isnan(loudness) and loudness > -70.0:
        #         normalized_float = pyln.normalize.loudness(filtered_audio, loudness, -10.0)

        #         peak = np.max(np.abs(normalized_float))
        #         if peak > 1.0:
        #             normalized_float = normalized_float / peak
        #         audio_array = (np.clip(normalized_float, -1.0, 1.0) * 32768.0).astype(np.int16)
        #     else:
        #         audio_array = (np.clip(filtered_audio, -1.0, 1.0) * 32768.0).astype(np.int16)
        # except Exception:
        #     audio_array = (np.clip(filtered_audio, -1.0, 1.0) * 32768.0).astype(np.int16)

        # Save the cleaned audio to the WAV file
        with wave.open(save_path, 'wb') as wav_file:
            wav_file.setnchannels(NUM_CHANNELS)
            wav_file.setsampwidth(BITS_PER_SAMPLE // 8)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(audio_array.tobytes())

        duration = len(audio_array) / SAMPLE_RATE
        
        # Log submission in database
        conn = sqlite3.connect('data.db')
        c = conn.cursor()
        c.execute("INSERT INTO submissions (username, filename, date, timestamp, duration) VALUES (?, ?, ?, ?, ?)", 
                  (username, filename, today, timestamp, duration))
        conn.commit()
        conn.close()
        
        print(f"[SERVER] Processed noise reduction and saved to: {save_path}")
        return jsonify({"message": "File uploaded and cleaned successfully", "filename": filename}), 200
    except Exception as e:
        print(f"[ERROR] Failed to process file: {e}")
        return jsonify({"error": str(e)}), 500
# def upload_audio():
#     username = request.authorization.username
#     today = datetime.now().strftime("%Y-%m-%d")
#     # Save with a timestamp to avoid overwrites
#     timestamp = int(time.time())
#     filename = f"audio_{username}_{timestamp}.wav"
#     save_path = os.path.join(UPLOAD_FOLDER, filename)
    
#     try:
#         raw_data = bytearray()
#         with wave.open(save_path, 'wb') as wav_file:
#             wav_file.setnchannels(NUM_CHANNELS)
#             wav_file.setsampwidth(BITS_PER_SAMPLE // 8)
#             wav_file.setframerate(SAMPLE_RATE)

#             frames = 0
#             while True:
#                 chunk = request.stream.read(4096)
#                 if not chunk: break
#                 raw_data.extend(chunk)
#                 wav_file.writeframes(chunk)
#                 frames += len(chunk) // 2
#         duration = frames / SAMPLE_RATE
#         conn = sqlite3.connect('data.db')
#         c = conn.cursor()
#         c.execute("INSERT INTO submissions (username, filename, date, timestamp, duration) VALUES (?, ?, ?, ?, ?)", (username, filename, today, timestamp, duration))
#         conn.commit()
#         conn.close()
#         print(f"[SERVER] Received raw PCM and saved to: {save_path}")
#         return jsonify({"message": "File uploaded successfully", "filename": filename}), 200
#     except Exception as e:
#         print(f"[ERROR] Failed to save file: {e}")
#         return jsonify({"error": str(e)}), 500

def init_db():
    conn = sqlite3.connect('data.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS prompts (date TEXT PRIMARY KEY, text TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS potential_prompts (prompt TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT,
                    filename TEXT,
                    date TEXT,
                    timestamp INTEGER,
                    duration REAL
                )''')
    conn.commit()
    conn.close()

# --- MAIN EXECUTION ---
if __name__ == '__main__':
    init_db()
    #start Flask in main thread
    app.run(host='0.0.0.0', port=8000)