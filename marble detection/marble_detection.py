
import cv2
import numpy as np

# =========================================
# CONFIGURATION
# =========================================

BACKGROUND_PATH = "empty_tube.png"

MIN_AREA = 150

# =========================================
# LOAD BACKGROUND
# =========================================

background = cv2.imread(
    BACKGROUND_PATH,
    cv2.IMREAD_GRAYSCALE
)

if background is None:
    raise FileNotFoundError("Background image not found")

# =========================================
# PROCESS IMAGE
# =========================================

def detect_object(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Difference with empty tube
    difference = cv2.absdiff(background, gray)

    # Binary threshold
    _, threshold = cv2.threshold(
        difference,
        30,
        255,
        cv2.THRESH_BINARY
    )

    # Remove small noise
    kernel = np.ones((5, 5), np.uint8)

    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        kernel
    )

    # Find contours
    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detected = False
    output = frame.copy()

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        detected = True

    return detected, output, threshold


# =========================================
# TEST ON SAVED IMAGE
# =========================================

image = cv2.imread("test_marble.png")

if image is None:
    raise FileNotFoundError("Test image not found")

detected, output, mask = detect_object(image)

print("Object detected:", detected)

cv2.imshow("Detection", output)
cv2.imshow("Binary mask", mask)

cv2.waitKey(0)
cv2.destroyAllWindows()
