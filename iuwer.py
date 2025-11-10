import cv2
import numpy as np
import time


HISTORY = 100
VAR_THRESH = 25         
DETECT_SHADOWS = True   
LEARNING_RATE = 0.001   
BLUR_KSIZE = (5, 5)
DIFF_THRESH = 15        
OPEN_ITERS = 1
DILATE_ITERS = 2
ERODE_ITERS = 1
MIN_AREA_RATIO = 0.0005 

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  
if not cap.isOpened():
    raise RuntimeError("Could not open camera 0")

ret, frame = cap.read()
if not ret:
    cap.release()
    raise RuntimeError("Could not read an initial frame from camera")

H, W = frame.shape[:2]
min_area = max(100, int(MIN_AREA_RATIO * (H * W)))

fgbg = cv2.createBackgroundSubtractorMOG2(
    history=HISTORY, varThreshold=VAR_THRESH, detectShadows=DETECT_SHADOWS
)

# Warm-up: let the subtractor see a few frames to stabilize
for _ in range(10):
    ret, frame = cap.read()
    if not ret:
        break
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), BLUR_KSIZE, 0)
    fgbg.apply(g, learningRate=0.5)

prev_gray = None
kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

print("Press 'q' or ESC to quit, 'r' to reset background.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Grayscale + denoise a bit
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, BLUR_KSIZE, 0)

    # --- Background subtraction ---
    fgmask = fgbg.apply(gray, learningRate=LEARNING_RATE)

    # If shadows are enabled, remove them (127 -> 0); keep only 255 as foreground
    if DETECT_SHADOWS:
        _, fgmask = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    else:
        # Ensure binary (sometimes you can get stray 0/255 already)
        _, fgmask = cv2.threshold(fgmask, 127, 255, cv2.THRESH_BINARY)

    # Clean up: erode small specks, then dilate to reconnect
    fgmask = cv2.erode(fgmask, kernel3, iterations=ERODE_ITERS)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel3, iterations=OPEN_ITERS)
    fgmask = cv2.dilate(fgmask, kernel3, iterations=DILATE_ITERS)

    # --- Frame differencing (helps with sudden motion) ---
    if prev_gray is not None:
        diff = cv2.absdiff(gray, prev_gray)
        _, diff = cv2.threshold(diff, DIFF_THRESH, 255, cv2.THRESH_BINARY)
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, kernel3, iterations=1)
        # Combine both cues
        fgmask = cv2.bitwise_or(fgmask, diff)

    # Keep for next loop
    prev_gray = gray

    # --- Contours ---
    # OpenCV version compatibility: findContours return signature differs
    contours_info = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_info) == 3:
        _, contours, _ = contours_info
    else:
        contours, _ = contours_info

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # Optional: filter very elongated/flat boxes that are often noise
        aspect = w / float(h) if h > 0 else 0
        if w < 5 or h < 5:
            continue
        if area < min_area:
            continue

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # --- Display ---
    cv2.imshow('Motion Detection', frame)
    cv2.imshow('Foreground Mask', fgmask)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27: 
        break
    if key == ord('r'):
        fgbg = cv2.createBackgroundSubtractorMOG2(
            history=HISTORY, varThreshold=VAR_THRESH, detectShadows=DETECT_SHADOWS
        )
        prev_gray = None
        print("Background reset.")

cap.release()
cv2.destroyAllWindows()
