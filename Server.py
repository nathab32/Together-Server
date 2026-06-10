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
TOPIC_AUDIO = "esp32/audio/stream"
CLIENT_ID = "linux_audio_hub"

# Global variables to track the active recording file
audio_file = None
recording_active = False

# --- MQTT CALLBACKS ---
def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        print("Successfully connected to MQTT Broker!")
        # Subscribe to both the control and audio topics
        client.subscribe(TOPIC_CONTROL)
        client.subscribe(TOPIC_AUDIO)
        print(f"Subscribed to:\n - {TOPIC_CONTROL}\n - {TOPIC_AUDIO}")
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    global audio_file, recording_active
    
    # Handle Control Signals (START / STOP)
    if msg.topic == TOPIC_CONTROL:
        command = msg.payload.decode('utf-8').strip()
        print(f"[CONTROL] Received command: {command}")
        
        if command == "START":
            if not recording_active:
                # Create a unique filename based on the current timestamp
                filename = f"recording_{int(time.time())}.raw"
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

    # Handle Incoming Raw Audio Chunks
    elif msg.topic == TOPIC_AUDIO:
        if recording_active and audio_file:
            # Write the binary payload directly into our open file
            audio_file.write(msg.payload)
            # Optional: print a dot to show streaming progress in real-time
            print(".", end="", flush=True)
        else:
            # This discards any stray data sent before START or after STOP
            pass

# --- MAIN EXECUTION ---
def run():
    # paho-mqtt v2.0+ requires specifying the CallbackAPIVersion
    client = mqtt_client.Client(callback_api_version=mqtt_client.CallbackAPIVersion.VERSION2, client_id=CLIENT_ID)
    client.on_connect = on_connect
    client.on_message = on_message

    print(f"Connecting to broker at {MQTT_BROKER}:{MQTT_PORT}...")
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    except Exception as e:
        print(f"Connection failed: {e}")
        return

    # Start the network loop to process incoming messages in the background
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\nDisconnecting from broker. Exiting...")
        if audio_file:
            audio_file.close()
        client.disconnect()

if __name__ == '__main__':
    run()