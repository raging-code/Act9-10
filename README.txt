Works on Raspberry Pi 4B and Raspberry Pi 5 (auto-detected).
Object_Detection/  python app.py   (needs models/detect.tflite + models/labelmap.txt, copy yours here)
Facial_recog/      sh download_models.sh   then   python app.py
Copy BG.png into each web/ folder. Both apps create their own .venv on first run (internet needed).
Optional voice: put models/vosk-model-small-en-us-0.15 in the project's models/ folder.
Run only one app at a time (shared webcam and port 8000).

Raspberry Pi 5 notes
- GPIO/buzzer uses lgpio (installed automatically; or: sudo apt install python3-lgpio). Buzzer: GPIO18 (pin 12) + GND.
- No 3.5 mm headphone jack: use HDMI, a USB speaker/sound card or Bluetooth for Mini-Bot's voice (aplay -l).
- The USB webcam is found automatically (Pi 5 reserves /dev/video0-7 for CSI ports).
- Use the official 5V/5A supply; a 3A supply limits USB power for the webcam.
