import time
import os
from paho.mqtt import client as mqtt_client
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURATION ---
# For local Windows testing: Use "localhost" or your Windows IP (e.g., "192.168.1.50")
# For production OCI: Use your OCI Public IP
MQTT_BROKER = os.getenv("SERVER")
MQTT_PORT = 1883
USERNAME = os.getenv("USER")
PASSWORD = os.getenv("PASSWORD")

TOPIC_CONTROL = "esp32/audio/control"
TOPIC_AUDIO_IN = "esp32/audio/in"
TOPIC_AUDIO_OUT = "esp32/audio/out"
CLIENT_ID = "linux_audio_hub"

# Global variables to track the active recording file
audio_file = None
recording_active = False
send_active = False
wav_file_path = "recording_1781924740.wav"
CHUNK_SIZE = 1024
DELAY_TIME = 0.1

# --- MQTT CALLBACKS ---
def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        print("Successfully connected to MQTT Broker!")
        # Subscribe to both the control and audio topics
        client.subscribe(TOPIC_CONTROL)
        client.subscribe(TOPIC_AUDIO_IN)
        print(f"Subscribed to:\n - {TOPIC_CONTROL}\n - {TOPIC_AUDIO_IN}")
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    global audio_file, recording_active, send_active, wav_file_path
    
    # Handle Control Signals
    if msg.topic == TOPIC_CONTROL:
        command = msg.payload.decode('utf-8').strip()
        print(f"[CONTROL] Received command: {command}")
        
        if command == "START":
            if not recording_active:
                # Create a unique filename based on the current timestamp
                filename = f"recording_{int(time.time())}.wav"
                try:
                    # Open file in 'wb' mode (Write Binary)
                    audio_file = open(filename, "wb")
                    recording_active = True
                    print(f"[SERVER] Started recording. Saving to: {filename}")
                except Exception as e:
                    print(f"[ERROR] Could not open file: {e}")
            else:
                print("[WARNING] Received START but already recording.")
                
        elif command == "STOP":
            if recording_active and audio_file:
                audio_file.close()
                audio_file = None
                recording_active = False
                print("[SERVER] Stopped recording. File saved and closed.")
            else:
                print("[WARNING] Received STOP but no active recording found.")

        elif command == "SEND":
            send_active = True
            file_size = os.path.getsize(wav_file_path)
            print(f"[INFO] File found: {wav_file_path} ({file_size / 1024:.2f} KB)")
            print("[SERVER] Starting to send.")
    # Handle Incoming Raw Audio Chunks
    elif msg.topic == TOPIC_AUDIO_IN:
        if recording_active and audio_file:
            try:
                # Write the binary payload directly into our open file
                audio_file.write(msg.payload)
                audio_file.flush()
                # Optional: print a dot to show streaming progress in real-time
                print(".", end="", flush=True)
            except Exception as e:
                print(f"\n[ERROR] failed writing chunk to disk: {e}")
                cleanup_audio_file()

def cleanup_audio_file():
    """Safely closes the active file and resets state variables."""
    global audio_file, recording_active
    if audio_file:
        try:
            audio_file.flush()
            os.fsync(audio_file.fileno()) # Force Windows/Linux OS to commit bytes to storage
            audio_file.close()
            print("\n[SERVER] File safely saved and closed.")
        except Exception as e:
            print(f"\n[ERROR] Closing file: {e}")
    audio_file = None
    recording_active = False

# --- MAIN EXECUTION ---
def run():
    global send_active, DELAY_TIME
    # paho-mqtt v2.0+ requires specifying the CallbackAPIVersion
    client = mqtt_client.Client(callback_api_version=mqtt_client.CallbackAPIVersion.VERSION2, client_id=CLIENT_ID)
    client.username_pw_set(USERNAME, PASSWORD)
    client.on_connect = on_connect
    client.on_message = on_message

    print(f"Connecting to broker...")
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    except Exception as e:
        print(f"Connection failed: {e}")
        return

    client.loop_start()
    print("Background thread started.")
    # Start the network loop to process incoming messages in the background
    try:
        while True:
            if send_active:
                try:
                    with open(wav_file_path, "rb") as f:
                        while send_active:
                            chunk = f.read(CHUNK_SIZE)
                            if not chunk:
                                send_active = False
                                break
                            client.publish(TOPIC_AUDIO_OUT, chunk)
                            # print(".", end="", flush=True)
                            # time.sleep(DELAY_TIME)
                        time.sleep(0.1)
                        print("\n[CONTROL] Sending STOP command...")
                        client.publish(TOPIC_CONTROL, "STOP_SEND", qos=1)
                except Exception as e:
                    print(f"\n[ERROR] Streaming interrupted: {e}")


    except KeyboardInterrupt:
        print("\n[INTERRUPT] Forced exit detected. Cleaning up files...")
    finally:
        cleanup_audio_file()
        client.loop_stop()
        client.disconnect()
        print("Program done")

if __name__ == '__main__':
    run()