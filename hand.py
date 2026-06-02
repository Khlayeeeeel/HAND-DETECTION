import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import time

class FixedHandDrawingApp:
    def __init__(self):
        # === FIXED MEDIAPIPE SETUP ===
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,  # INCREASED for stability
            min_tracking_confidence=0.7,   # INCREASED for stability
            model_complexity=1
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # === CANVAS ===
        self.canvas = None
        self.prev_point = None
        
        # === SIMPLE SMOOTHING ===
        self.point_buffer = deque(maxlen=3)  # Smaller = more responsive
        
        # === MODE ===
        self.mode = 'DRAW'
        self.color = (0, 255, 0)  # Green
        self.size = 5
        
        # === GESTURE STABILITY ===
        self.last_gesture = 'DRAW'
        self.gesture_count = 0
        
        # === FPS ===
        self.prev_time = time.time()
        
    def get_finger_state(self, landmarks):
        """Simple, reliable finger detection"""
        fingers = []
        
        # Get wrist as reference
        wrist_y = landmarks[0].y
        
        # Check each finger (Index=8, Middle=12, Ring=16, Pinky=20)
        # Compare tip y vs pip y (lower y = higher on screen)
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        
        for tip, pip in zip(tips, pips):
            # If tip is above pip (smaller y), finger is extended
            is_open = landmarks[tip].y < landmarks[pip].y
            fingers.append(is_open)
        
        return fingers
    
    def detect_gesture(self, fingers):
        """Reliable gesture detection with hysteresis"""
        index, middle, ring, pinky = fingers
        count = sum(fingers)
        
        # Map to gesture
        if count == 0:
            new_gesture = 'ERASE'
        elif count == 1 and index:
            new_gesture = 'DRAW'
        elif count == 2 and index and middle:
            new_gesture = 'RED'
        elif count == 3 and index and middle and ring:
            new_gesture = 'BLUE'
        elif count == 4:
            new_gesture = 'CLEAR'
        else:
            new_gesture = self.last_gesture  # Keep previous
        
        # Simple stability: need 3 same detections to switch
        if new_gesture == self.last_gesture:
            self.gesture_count += 1
        else:
            self.gesture_count = 0
            self.last_gesture = new_gesture
        
        if self.gesture_count >= 3:
            return new_gesture
        return self.mode
    
    def smooth_point(self, point):
        """Simple moving average"""
        self.point_buffer.append(point)
        if len(self.point_buffer) < 2:
            return point
        
        x = int(sum(p[0] for p in self.point_buffer) / len(self.point_buffer))
        y = int(sum(p[1] for p in self.point_buffer) / len(self.point_buffer))
        return (x, y)
    
    def run(self):
        cap = cv2.VideoCapture(0)
        
        # Set reasonable resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("=== HAND DRAWING APP ===")
        print("Show your hand to the camera")
        print("Gestures: Index=Draw | Fist=Erase | 2fingers=Red | 3fingers=Blue | 4fingers=Clear")
        print("Press Q to quit")
        
        while True:
            success, frame = cap.read()
            if not success:
                print("Camera failed!")
                break
            
            # Mirror for natural feel
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Init canvas
            if self.canvas is None:
                self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Convert to RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            
            status_text = "No hand detected - show your hand!"
            finger_tip = None
            
            # === HAND DETECTED ===
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                
                # Draw skeleton (green lines, red dots)
                self.mp_draw.draw_landmarks(
                    frame, hand, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                
                # Get finger states
                fingers = self.get_finger_state(hand.landmark)
                
                # Detect gesture
                new_mode = self.detect_gesture(fingers)
                
                # Handle mode change
                if new_mode == 'CLEAR':
                    self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
                    self.mode = 'DRAW'
                    self.color = (0, 255, 0)
                    status_text = "CLEARED!"
                elif new_mode == 'RED':
                    self.mode = 'DRAW'
                    self.color = (0, 0, 255)
                    status_text = "RED PEN"
                elif new_mode == 'BLUE':
                    self.mode = 'DRAW'
                    self.color = (255, 0, 0)
                    status_text = "BLUE PEN"
                elif new_mode == 'ERASE':
                    self.mode = 'ERASE'
                    status_text = "ERASER"
                else:
                    self.mode = 'DRAW'
                    status_text = f"DRAWING (fingers: {sum(fingers)})"
                
                # Get index finger tip (landmark 8)
                lm = hand.landmark[8]
                x = int(lm.x * w)
                y = int(lm.y * h)
                
                # Smooth the point
                finger_tip = self.smooth_point((x, y))
                
                # === DRAWING LOGIC ===
                if self.mode == 'DRAW':
                    if self.prev_point is not None:
                        # Draw LINE from previous to current
                        cv2.line(self.canvas, self.prev_point, finger_tip, 
                                self.color, self.size, cv2.LINE_AA)
                    self.prev_point = finger_tip
                    
                elif self.mode == 'ERASE':
                    if self.prev_point is not None:
                        # Erase with black line
                        cv2.line(self.canvas, self.prev_point, finger_tip, 
                                (0, 0, 0), 30, cv2.LINE_AA)
                    self.prev_point = finger_tip
                else:
                    self.prev_point = None
            else:
                # No hand - reset
                self.prev_point = None
                self.point_buffer.clear()
            
            # === COMBINE CANVAS + CAMERA ===
            # Create mask from canvas
            gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
            
            # Merge
            mask_inv = cv2.bitwise_not(mask)
            bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
            fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
            output = cv2.add(bg, fg)
            
            # === UI ===
            # Top bar
            cv2.rectangle(output, (0, 0), (w, 70), (0, 0, 0), -1)
            cv2.rectangle(output, (0, 0), (w, 70), (255, 255, 255), 1)
            
            # Mode text
            color_display = self.color if self.mode == 'DRAW' else (128, 128, 128)
            cv2.putText(output, f"MODE: {self.mode}", (10, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color_display, 2)
            
            # Status
            cv2.putText(output, status_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Color indicator
            cv2.circle(output, (300, 35), 15, self.color, -1)
            cv2.circle(output, (300, 35), 15, (255, 255, 255), 2)
            
            # Help at bottom
            cv2.putText(output, 
                       "Index=Draw | Fist=Erase | 2fingers=Red | 3fingers=Blue | 4fingers=Clear | Q=Quit",
                       (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            
            # Cursor
            if finger_tip:
                cursor_size = self.size if self.mode == 'DRAW' else 20
                cv2.circle(output, finger_tip, cursor_size, (255, 255, 255), 2)
                cv2.circle(output, finger_tip, 3, (0, 0, 0), -1)
            
            # Show
            cv2.imshow('Hand Drawing (FIXED)', output)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = FixedHandDrawingApp()
    app.run()