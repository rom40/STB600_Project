
import cv2
import numpy as np
import threading
import queue
import time
import os

from datetime import datetime
from pypylon import pylon


# ============================================================
# CONFIGURATION
# ============================================================

EXPOSURE_TIME = 50.0       # Microseconds
DISPLAY_WIDTH = 1200

BACKGROUND_FRAMES = 40

DETECTION_SCALE = 0.5
DIFF_THRESHOLD = 25
MIN_OBJECT_AREA = 300

MISSING_FRAMES_TO_RESET = 5
PRE_ROLL_FRAMES = 4

OUTPUT_FOLDER = "images/inspection"

SAVE_QUEUE_SIZE = 64
JPEG_QUALITY = 95


# ============================================================
# GLOBAL STATE
# ============================================================

save_queue = queue.Queue(maxsize=SAVE_QUEUE_SIZE)

background = None

inspection_active = False
inspection_folder = None
inspection_frame_count = 0
missing_frames = 0

dropped_save_frames = 0

pre_roll = []

running = True


# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def initialize_camera():

    factory = pylon.TlFactory.GetInstance()
    devices = factory.EnumerateDevices()

    if not devices:
        raise RuntimeError("No Basler camera found.")

    camera = pylon.InstantCamera(
        factory.CreateDevice(devices[0])
    )

    camera.Open()

    try:
        # Disable automatic exposure and gain
        camera.ExposureAuto.SetValue("Off")
        camera.GainAuto.SetValue("Off")

        # Configure exposure
        camera.ExposureTime.SetValue(EXPOSURE_TIME)

        # Select color format
        available_formats = camera.PixelFormat.GetSymbolics()

        print("\nAvailable pixel formats:")
        print(available_formats)

        if "BayerRG8" not in available_formats:
            raise RuntimeError(
                "BayerRG8 is not available on this camera."
            )

        camera.PixelFormat.SetValue("BayerRG8")

        print("\nCamera:", camera.GetDeviceInfo().GetModelName())
        print("Serial:", camera.GetDeviceInfo().GetSerialNumber())
        print("Pixel format:", camera.PixelFormat.GetValue())
        print("Exposure:", camera.ExposureTime.GetValue(), "us")

        # Convert Bayer image into BGR color image
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed

        # Start acquisition
        camera.StartGrabbing(pylon.GrabStrategy_OneByOne)

        print("\nCamera initialized successfully.")

        return camera, converter

    except Exception:
        camera.Close()
        raise


# ============================================================
# IMAGE ACQUISITION
# ============================================================

def acquire_image(camera, converter):

    grab_result = camera.RetrieveResult(
        5000,
        pylon.TimeoutHandling_ThrowException
    )

    try:
        if not grab_result.GrabSucceeded():
            return None

        image = converter.Convert(grab_result)

        # Keep original color image
        frame = image.GetArray().copy()

        return frame

    finally:
        grab_result.Release()


# ============================================================
# BACKGROUND CALIBRATION
# ============================================================

def build_background(camera, converter):

    global background

    print("\nBuilding background reference...")
    print("Make sure the inspection area is empty!")

    frames = []

    for i in range(BACKGROUND_FRAMES):

        frame = acquire_image(camera, converter)

        if frame is None:
            continue

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        small = cv2.resize(
            gray,
            None,
            fx=DETECTION_SCALE,
            fy=DETECTION_SCALE,
            interpolation=cv2.INTER_AREA
        )

        frames.append(small.astype(np.float32))

        print(
            f"Background calibration: "
            f"{i + 1}/{BACKGROUND_FRAMES}",
            end="\r"
        )

    if len(frames) < 10:
        raise RuntimeError(
            "Not enough frames to build background."
        )

    background = np.mean(frames, axis=0).astype(np.uint8)

    print("\nBackground reference ready!")


# ============================================================
# OBJECT DETECTION
# ============================================================


def detect_object(frame):

    global background

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    small = cv2.resize(
        gray,
        None,
        fx=DETECTION_SCALE,
        fy=DETECTION_SCALE,
        interpolation=cv2.INTER_AREA
    )

    # Background subtraction
    difference = cv2.absdiff(small, background)

    _, mask = cv2.threshold(
        difference,
        DIFF_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # Remove noise
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find objects
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return False, None, None, None

    largest = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(largest)

    if area < MIN_OBJECT_AREA:
        return False, None, None, None

    # Bounding box in original resolution
    scale = 1.0 / DETECTION_SCALE

    x, y, w, h = cv2.boundingRect(largest)

    x = int(x * scale)
    y = int(y * scale)
    w = int(w * scale)
    h = int(h * scale)

    # Resize mask to original resolution
    full_mask = cv2.resize(
        mask,
        (frame.shape[1], frame.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    # Extract object from original color image
    isolated = cv2.bitwise_and(
        frame,
        frame,
        mask=full_mask
    )

    return True, (x, y, w, h), full_mask, isolated



# ============================================================
# ASYNCHRONOUS IMAGE SAVING
# ============================================================

def saving_loop():

    print("Saving thread started.")

    while True:

        item = save_queue.get()

        try:
            if item is None:
                break

            image_path, frame = item

            cv2.imwrite(
                image_path,
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

        except Exception as error:
            print("Saving error:", error)

        finally:
            save_queue.task_done()

    print("Saving thread stopped.")


def enqueue_frame(frame):

    global inspection_frame_count
    global dropped_save_frames

    if inspection_folder is None:
        return

    filename = (
        f"frame_{inspection_frame_count:05d}.jpg"
    )

    path = os.path.join(
        inspection_folder,
        filename
    )

    try:
        save_queue.put_nowait(
            (path, frame.copy())
        )

        inspection_frame_count += 1

    except queue.Full:

        dropped_save_frames += 1


# ============================================================
# INSPECTION MANAGEMENT
# ============================================================

def start_inspection():

    global inspection_active
    global inspection_folder
    global inspection_frame_count
    global missing_frames

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    inspection_folder = os.path.join(
        OUTPUT_FOLDER,
        f"marble_{timestamp}"
    )

    os.makedirs(
        inspection_folder,
        exist_ok=True
    )

    inspection_frame_count = 0
    missing_frames = 0

    inspection_active = True

    print("\n===================================")
    print("MARBLE DETECTED")
    print("Inspection started:", timestamp)
    print("===================================")

    # Save frames captured just before detection
    for frame in pre_roll:
        enqueue_frame(frame)


def finish_inspection():

    global inspection_active
    global inspection_folder
    global inspection_frame_count
    global missing_frames

    print("\n===================================")
    print("INSPECTION FINISHED")
    print("Frames saved:", inspection_frame_count)
    print("===================================\n")

    inspection_active = False
    inspection_folder = None
    inspection_frame_count = 0
    missing_frames = 0


# ============================================================
# DISPLAY
# ============================================================

def display_frame(frame, detected, bbox):

    display = frame.copy()

    if detected and bbox is not None:

        x, y, w, h = bbox

        cv2.rectangle(
            display,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            display,
            "OBJECT DETECTED",
            (x, max(30, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    status = (
        "INSPECTION ACTIVE"
        if inspection_active
        else "WAITING FOR OBJECT"
    )

    cv2.putText(
        display,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255) if inspection_active else (255, 255, 255),
        2
    )

    # Resize only for display, never for image processing
    height, width = display.shape[:2]

    new_height = int(
        height * DISPLAY_WIDTH / width
    )

    display = cv2.resize(
        display,
        (DISPLAY_WIDTH, new_height),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(
        "Marble Inspection",
        display
    )


# ============================================================
# MAIN INSPECTION LOOP
# ============================================================

def run_inspection(camera, converter):

    global inspection_active
    global missing_frames
    global running

    build_background(camera, converter)

    pre_roll.clear()

    print("\nInspection system ready.")
    print("Press Q to quit.")
    print("Press B to manually trigger an inspection.")
    print("Press + / - to adjust exposure.")

    frame_counter = 0
    start_time = time.perf_counter()
    last_report = start_time

    while running and camera.IsGrabbing():

        frame = acquire_image(camera, converter)

        if frame is None:
            continue

        frame_counter += 1

        # Automatic object detection
        detected, bbox, mask, isolated = detect_object(frame)


        if detected:

            if not inspection_active:
                start_inspection()

            missing_frames = 0

            # Save only the isolated marble
            enqueue_frame(isolated)

        else:

            if inspection_active:

                missing_frames += 1

                if missing_frames >= MISSING_FRAMES_TO_RESET:
                    finish_inspection()

        # Keep recent frames for pre-roll
        if not inspection_active:
            pre_roll.append(frame.copy())

            if len(pre_roll) > PRE_ROLL_FRAMES:
                pre_roll.pop(0)

        # Display image
        display_frame(
            frame,
            detected,
            bbox
        )

        # FPS report
        now = time.perf_counter()

        if now - last_report >= 5.0:

            fps = frame_counter / (now - start_time)

            print(
                f"Processing FPS: {fps:.2f} | "
                f"Saved frames: {inspection_frame_count} | "
                f"Dropped save frames: {dropped_save_frames}"
            )

            last_report = now

        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            running = False

        elif key == ord("b"):

            if not inspection_active:
                start_inspection()

        elif key in (ord("+"), ord("=")):

            new_exposure = min(
                camera.ExposureTime.GetValue() + 10,
                camera.ExposureTime.GetMax()
            )

            camera.ExposureTime.SetValue(new_exposure)

            print("Exposure:", new_exposure, "us")

        elif key == ord("-"):

            new_exposure = max(
                camera.ExposureTime.GetValue() - 10,
                camera.ExposureTime.GetMin()
            )

            camera.ExposureTime.SetValue(new_exposure)

            print("Exposure:", new_exposure, "us")

    if inspection_active:
        finish_inspection()


# ============================================================
# MAIN
# ============================================================

def main():

    camera = None
    saver_thread = None

    os.makedirs(
        OUTPUT_FOLDER,
        exist_ok=True
    )

    try:

        # Initialize camera
        camera, converter = initialize_camera()

        # Start image saving thread
        saver_thread = threading.Thread(
            target=saving_loop,
            daemon=True
        )

        saver_thread.start()

        # Run inspection
        run_inspection(
            camera,
            converter
        )

    except KeyboardInterrupt:

        print("\nInterrupted by user.")

    except Exception as error:

        print("\nFATAL ERROR:", error)

    finally:

        print("\nStopping system...")

        if camera is not None:

            try:
                if camera.IsGrabbing():
                    camera.StopGrabbing()

                if camera.IsOpen():
                    camera.Close()

            except Exception as error:
                print("Camera shutdown error:", error)

        cv2.destroyAllWindows()

        # Finish pending image saving
        if saver_thread is not None:

            save_queue.join()
            save_queue.put(None)
            saver_thread.join()

        print("System stopped.")


if __name__ == "__main__":
    main()
