import cv2
import numpy as np
import speech_recognition as sr
from collections import deque
import mediapipe as mp
import threading
import time
from pygame import mixer
import os

# Initialize pygame mixer for sound
mixer.init()

# Load sound file
SOUND_FILE = 'six_seven_sound.mp3'
sound_loaded = False

if os.path.exists(SOUND_FILE):
    try:
        six_seven_sound = mixer.Sound(SOUND_FILE)
        sound_loaded = True
        print(f"✓ Sound loaded: {SOUND_FILE}")
    except Exception as e:
        print(f"✗ Error loading sound: {e}")
else:
    print(f"✗ Sound file not found: {SOUND_FILE}")
    print(f"  Place '{SOUND_FILE}' in the same folder as this script")

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize speech recognizer with optimized settings
r = sr.Recognizer()
r.energy_threshold = 300  # Lower threshold for better detection
r.dynamic_energy_threshold = True  # Auto-adjust to ambient noise
r.pause_threshold = 1.0  # Wait 1 full second of silence before ending phrase
r.phrase_threshold = 0.1  # Start detecting speech quickly
r.non_speaking_duration = 0.5  # Allow brief pauses within sentences

# Subtitle buffer
subtitle_buffer = deque(maxlen=5)
current_gesture = ""
last_added_gesture = ""
gesture_stable_frames = 0
GESTURE_STABILITY_THRESHOLD = 15

# Six-seven gesture tracking
hand_y_history = deque(maxlen=8)
last_six_seven_time = 0
SIX_SEVEN_COOLDOWN = 1.5


def count_fingers(hand_landmarks):
    """Count extended fingers"""
    fingers = []

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)


def recognize_gesture(hand_landmarks):
    """Recognize hand gestures for sentence formation - EXPANDED"""
    finger_count = count_fingers(hand_landmarks)

    # Key landmark points
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    thumb_mcp = hand_landmarks.landmark[2]
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    index_mcp = hand_landmarks.landmark[5]
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    middle_mcp = hand_landmarks.landmark[9]
    ring_tip = hand_landmarks.landmark[16]
    ring_pip = hand_landmarks.landmark[14]
    ring_mcp = hand_landmarks.landmark[13]
    pinky_tip = hand_landmarks.landmark[20]
    pinky_pip = hand_landmarks.landmark[18]
    pinky_mcp = hand_landmarks.landmark[17]
    wrist = hand_landmarks.landmark[0]

    # Calculate distances
    thumb_index_dist = np.sqrt((thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2)
    thumb_middle_dist = np.sqrt((thumb_tip.x - middle_tip.x) ** 2 + (thumb_tip.y - middle_tip.y) ** 2)
    thumb_ring_dist = np.sqrt((thumb_tip.x - ring_tip.x) ** 2 + (thumb_tip.y - ring_tip.y) ** 2)
    thumb_pinky_dist = np.sqrt((thumb_tip.x - pinky_tip.x) ** 2 + (thumb_tip.y - pinky_tip.y) ** 2)
    index_middle_dist = np.sqrt((index_tip.x - middle_tip.x) ** 2 + (index_tip.y - middle_tip.y) ** 2)
    index_ring_dist = np.sqrt((index_tip.x - ring_tip.x) ** 2 + (index_tip.y - ring_tip.y) ** 2)
    middle_ring_dist = np.sqrt((middle_tip.x - ring_tip.x) ** 2 + (middle_tip.y - ring_tip.y) ** 2)
    ring_pinky_dist = np.sqrt((ring_tip.x - pinky_tip.x) ** 2 + (ring_tip.y - pinky_tip.y) ** 2)

    # Hand orientation - more accurate
    palm_up = middle_pip.y < wrist.y
    palm_down = middle_pip.y > wrist.y
    palm_forward = abs(middle_pip.y - wrist.y) < 0.05  # Hand vertical

    # Check finger states - more accurate with pip comparison
    thumb_up = thumb_tip.y < thumb_ip.y
    thumb_extended = thumb_tip.x < thumb_mcp.x if thumb_tip.x < 0.5 else thumb_tip.x > thumb_mcp.x
    index_up = index_tip.y < index_pip.y - 0.02
    middle_up = middle_tip.y < middle_pip.y - 0.02
    ring_up = ring_tip.y < ring_pip.y - 0.02
    pinky_up = pinky_tip.y < pinky_pip.y - 0.02
    
    # Finger curled checks
    index_curled = index_tip.y > index_pip.y
    middle_curled = middle_tip.y > middle_pip.y
    ring_curled = ring_tip.y > ring_pip.y
    pinky_curled = pinky_tip.y > pinky_pip.y

    # === PRIORITY GESTURES (check these first) ===
    
    # Fist - must check before finger counts
    if finger_count == 0:
        if palm_down:
            return "Stop / Wait"
        elif palm_up:
            return "Please / Request"
        else:
            return "No / Disagree"

    # OK sign - thumb and index circle
    if thumb_index_dist < 0.04 and middle_up and ring_up and pinky_up:
        return "OK / Fine"

    # Pinch gesture - small items
    if thumb_index_dist < 0.03 and not middle_up and not ring_up and not pinky_up:
        if palm_up:
            return "A / An / Small"
        else:
            return "The / This"

    # === ONE FINGER GESTURES ===
    
    if finger_count == 1:
        if index_up and not middle_up and not ring_up and not pinky_up:
            if palm_down:
                if index_tip.x < 0.3:
                    return "Left / There"
                elif index_tip.x > 0.7:
                    return "Right / Here"
                else:
                    return "You / Point"
            elif palm_up:
                return "I / Me"
            else:
                return "One / First"
        
        elif thumb_up and not index_up:
            if thumb_tip.y < wrist.y - 0.1:
                return "Yes / Good / Agree"
            elif thumb_tip.y > wrist.y + 0.1:
                return "No / Bad / Disagree"
            else:
                return "Maybe / OK"
        
        elif middle_up and not index_up and not ring_up:
            return "Not / Don't / Negative"
        
        elif ring_up and not index_up and not middle_up:
            return "Three (ring) / Special"
        
        elif pinky_up and not index_up and not middle_up:
            return "Promise / Later / Wait"

    # === TWO FINGER GESTURES ===
    
    if finger_count == 2:
        if index_up and middle_up and not ring_up and not pinky_up:
            if index_middle_dist < 0.03:  # Fingers together
                if palm_forward:
                    return "Two / Second"
                elif palm_up:
                    return "Want / Need"
                else:
                    return "Peace / Victory"
            else:  # Fingers apart
                if palm_up:
                    return "Both / Two things"
                else:
                    return "Choose / Select"
        
        elif thumb_up and index_up and not middle_up:
            if thumb_index_dist > 0.15:  # L-shape
                return "Like / Love / Loser"
            else:
                return "Gun / Shoot / Point"
        
        elif index_up and pinky_up and not middle_up and not ring_up:
            if palm_forward:
                return "Rock / Metal"
            else:
                return "Call / Phone / Talk"
        
        elif thumb_up and pinky_up and not index_up:
            return "Hang loose / Relax / Call me"
        
        elif middle_up and ring_up and not index_up and not pinky_up:
            return "Two (middle+ring)"

    # === THREE FINGER GESTURES ===
    
    if finger_count == 3:
        if index_up and middle_up and ring_up and not pinky_up:
            if thumb_extended:
                return "Four (no pinky) / Most"
            elif palm_up:
                return "Give / Take / Receive"
            elif palm_down:
                return "Go / Come / Move"
            else:
                return "Three / Third"
        
        elif thumb_up and index_up and middle_up and not ring_up:
            if palm_up:
                return "Can / Will / Able"
            else:
                return "Three (thumb+fingers)"
        
        elif index_up and middle_up and pinky_up and not ring_up:
            return "Three (spread) / ILY variant"
        
        elif thumb_up and index_up and pinky_up:
            return "ILY / I Love You"

    # === FOUR FINGER GESTURES ===
    
    if finger_count == 4:
        if not thumb_extended or not thumb_up:
            if palm_up:
                return "What / Which / Question"
            elif palm_down:
                return "Who / When / Where"
            elif palm_forward:
                return "Four / Stop"
        else:
            if palm_up:
                return "Five (almost) / All"
            else:
                return "Four / Many"

    # === FIVE FINGER GESTURES (OPEN HAND) ===
    
    if finger_count == 5:
        # Check hand angle and position
        if palm_up:
            if wrist.y > middle_tip.y + 0.1:
                return "Give / Offer / Receive"
            else:
                return "Hello / Hi / Wave"
        elif palm_down:
            if wrist.y < middle_tip.y - 0.15:
                return "Thank You / Namaste"
            else:
                return "Stop / Wait / Halt"
        elif palm_forward:
            # Check if waving (would need motion detection)
            return "Hello / Stop / Five"
        else:
            return "Help / Attention / Look"

    # === SPECIAL COMBINED GESTURES ===
    
    # Closed fingers with specific patterns
    if thumb_middle_dist < 0.05 and not index_up and middle_up:
        return "Money / Pay / Expensive"
    
    if thumb_ring_dist < 0.05 and not middle_up:
        return "Medicine / Pill"
    
    # All fingers touching thumb (beak/talking)
    if (thumb_index_dist < 0.05 and thumb_middle_dist < 0.05 and 
        thumb_ring_dist < 0.05 and thumb_pinky_dist < 0.05):
        return "Talk / Speak / Quiet"
    
    # Fingers together pointing
    if (index_up and middle_up and ring_up and pinky_up and 
        index_middle_dist < 0.02 and middle_ring_dist < 0.02):
        if palm_down:
            return "Forward / Ahead / Go"
        elif palm_up:
            return "Up / Above / Sky"
        else:
            return "Together / United"

    # Default fallback
    return f"{finger_count} fingers"


def detect_six_seven_simple(hand_y_history):
    """Detect any up/down movement with both hands"""
    if len(hand_y_history) < 4:
        return False

    recent_frames = list(hand_y_history)[-4:]
    two_hand_count = sum(1 for frame in recent_frames if len(frame) == 2)

    if two_hand_count < 3:
        return False

    two_hand_frames = [frame for frame in recent_frames if len(frame) == 2]

    if len(two_hand_frames) < 3:
        return False

    movements_detected = 0

    for i in range(len(two_hand_frames) - 1):
        curr = two_hand_frames[i]
        next_frame = two_hand_frames[i + 1]

        hand1_move = abs(next_frame[0] - curr[0])
        hand2_move = abs(next_frame[1] - curr[1])

        if hand1_move > 0.015 and hand2_move > 0.015:
            movements_detected += 1

    return movements_detected >= 2


def speech_recognition_thread():
    """Optimized speech recognition thread with reduced latency"""
    global subtitle_buffer

    with sr.Microphone() as source:
        print("Adjusting for ambient noise (quick calibration)...")
        r.adjust_for_ambient_noise(source, duration=0.5)  # Reduced from 1 second
        print("Listening for speech... (optimized for low latency)\n")

        while True:
            try:
                # No phrase time limit - let natural pauses determine sentence end
                audio = r.listen(source, timeout=1, phrase_time_limit=None)
                
                # Non-blocking recognition - process immediately
                try:
                    text = r.recognize_google(audio)
                    if text:  # Only add non-empty results
                        subtitle_buffer.append(f"Speech: {text}")
                        
                        if "stop listening" in text.lower():
                            subtitle_buffer.append("Stopping...")
                            break
                            
                except sr.UnknownValueError:
                    # Speech was unintelligible - skip without error
                    pass
                except sr.RequestError as e:
                    subtitle_buffer.append(f"Network Error: Check connection")
                    time.sleep(1)  # Brief pause on network error
                    
            except sr.WaitTimeoutError:
                # No speech detected - continue immediately
                continue
            except Exception as e:
                # Unexpected error - log and continue
                print(f"Recognition error: {e}")
                continue


# Start speech recognition in separate thread
speech_thread = threading.Thread(target=speech_recognition_thread, daemon=True)
speech_thread.start()

# Open camera with error checking
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("\n❌ ERROR: Cannot open camera!")
    print("Trying alternative camera indices...")
    for i in range(1, 5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"✓ Camera found at index {i}")
            break
    
    if not cap.isOpened():
        print("\n❌ FATAL: No camera found!")
        print("Please check:")
        print("  1. Camera is connected")
        print("  2. Camera permissions are granted")
        print("  3. No other app is using the camera")
        input("Press Enter to exit...")
        exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Verify camera is working
ret, test_frame = cap.read()
if not ret or test_frame is None:
    print("\n❌ ERROR: Camera opened but cannot read frames!")
    print("Try closing other applications using the camera.")
    cap.release()
    input("Press Enter to exit...")
    exit(1)

print("\n✓ Camera started successfully!")
print("Press ESC to quit.")
print("Show hand gestures to the camera!")
print("Move both hands up and down for Six-Seven gesture!")
print("⚡ Speech recognition optimized for LOW LATENCY\n")

last_gesture_time = time.time()
gesture_display_duration = 1

while cap.isOpened():
    success, frame = cap.read()
    if not success or frame is None:
        print("\n⚠ Warning: Failed to read frame from camera")
        continue  # Try next frame instead of breaking

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    detected_gesture = None
    current_hand_y_positions = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

            detected_gesture = recognize_gesture(hand_landmarks)
            wrist_y = hand_landmarks.landmark[0].y
            current_hand_y_positions.append(wrist_y)

    hand_y_history.append(current_hand_y_positions)

    # Six-seven gesture detection
    current_time = time.time()
    if (len(current_hand_y_positions) == 2 and
            current_time - last_six_seven_time > SIX_SEVEN_COOLDOWN and
            detect_six_seven_simple(hand_y_history)):

        subtitle_buffer.append("Gesture: Six-Seven / Meh")
        last_added_gesture = "Six-Seven"
        last_six_seven_time = current_time
        last_gesture_time = current_time

        if sound_loaded:
            try:
                six_seven_sound.play()
            except Exception as e:
                print(f"Sound playback error: {e}")

        cv2.putText(frame, "SIX-SEVEN DETECTED!", (w // 2 - 200, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4, cv2.LINE_AA)

    # Gesture stability check
    if detected_gesture and detected_gesture != "Six-Seven":
        if detected_gesture == current_gesture:
            gesture_stable_frames += 1
        else:
            current_gesture = detected_gesture
            gesture_stable_frames = 1

        if gesture_stable_frames >= GESTURE_STABILITY_THRESHOLD and detected_gesture != last_added_gesture:
            subtitle_buffer.append(f"Gesture: {detected_gesture}")
            last_added_gesture = detected_gesture
            last_gesture_time = time.time()
    else:
        if detected_gesture != "Six-Seven":
            gesture_stable_frames = 0
            current_gesture = ""

    # Create overlay for captions
    overlay = frame.copy()
    caption_height = min(200, h // 3)
    cv2.rectangle(overlay, (0, h - caption_height), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    # Display current gesture
    if current_gesture and time.time() - last_gesture_time < gesture_display_duration:
        stability_percent = min(100, int((gesture_stable_frames / GESTURE_STABILITY_THRESHOLD) * 100))
        gesture_text = f"Detecting: {current_gesture} [{stability_percent}%]"
        cv2.putText(frame, gesture_text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)

    # Both hands feedback
    if len(current_hand_y_positions) == 2:
        cv2.putText(frame, "Both Hands Detected - Move for Six-Seven", (10, h - caption_height - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2, cv2.LINE_AA)

    # Display subtitle buffer
    buffer_copy = list(subtitle_buffer)
    y_start = h - 30
    line_height = 35

    for i, text in enumerate(reversed(buffer_copy)):
        y_pos = y_start - (i * line_height)

        cv2.putText(frame, text, (12, y_pos + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

        color = (0, 255, 0) if "Speech:" in text else (255, 200, 0)
        cv2.putText(frame, text, (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    # Instructions
    cv2.putText(frame, "ESC: Quit | Say 'stop listening' to end", (10, h - caption_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.imshow("Hand Gesture & Speech Recognition", frame)

    if cv2.waitKey(5) & 0xFF == 27:
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
hands.close()
mixer.quit()
print("Application closed.")
