
import cv2
import numpy as np
import json
import os
import time
import datetime
import threading
import queue

from pypylon import pylon


# ============================================================
# CONFIGURATION
# ============================================================

EXPOSURE_TIME = 20       # Microseconds
EXPOSURE_STEP = 50

DISPLAY_WIDTH = 1200

BURST_DURATION = 3.0
BURST_FOLDER = "images/bursts"
IMAGE_FOLDER = "images/calibration"

CALIBRATION_FILE = "camera_calibration.json"

# Maximum number of frames waiting to be saved
# Each full-resolution BGR frame is approximately 15 MB.
SAVE_QUEUE_SIZE = 256

# JPEG quality for burst images
JPEG_QUALITY = 95


# ============================================================
# GLOBAL VARIABLES
# ============================================================

camera = None
converter = None

latest_frame = None
frozen_frame = None

latest_lock = threading.Lock()
recording_lock = threading.Lock()
stats_lock = threading.Lock()

stop_event = threading.Event()

is_frozen = False
is_recording = False

recording_end = 0
recording_folder = None
recording_index = 0

frames_queued = 0
frames_dropped = 0

save_queue = queue.Queue(maxsize=SAVE_QUEUE_SIZE)

pixels_per_mm = None
camera_model = "Unknown"

points = []

scale_x = 1.0
scale_y = 1.0

last_burst_reported = True


# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def initialize_camera():

    global camera
    global converter
    global camera_model

    tl_factory = pylon.TlFactory.GetInstance()
    devices = tl_factory.EnumerateDevices()

    if not devices:
        raise RuntimeError("No Basler camera found.")

    camera = pylon.InstantCamera(
        tl_factory.CreateDevice(devices[0])
    )

    camera.Open()

    camera_model = camera.GetDeviceInfo().GetModelName()

    print("\n========== CAMERA ==========")
    print("Model:", camera_model)
    print("Serial:", camera.GetDeviceInfo().GetSerialNumber())

    # Disable automatic exposure
    try:
        camera.ExposureAuto.SetValue("Off")
    except Exception:
        print("Could not disable automatic exposure.")

    # Disable automatic gain
    try:
        camera.GainAuto.SetValue("Off")
    except Exception:
        print("Could not disable automatic gain.")

    # Set exposure
    minimum = camera.ExposureTime.GetMin()
    maximum = camera.ExposureTime.GetMax()

    exposure = max(
        minimum,
        min(EXPOSURE_TIME, maximum)
    )

    camera.ExposureTime.SetValue(exposure)

    print(
        "Resolution:",
        camera.Width.GetValue(),
        "x",
        camera.Height.GetValue()
    )

    print("Exposure:", camera.ExposureTime.GetValue(), "us")

    # Image converter
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    # Start acquisition
    camera.StartGrabbing(pylon.GrabStrategy_OneByOne)

    print("Camera acquisition started.")


# ============================================================
# ACQUISITION THREAD
# ============================================================

def acquisition_loop():

    global latest_frame
    global is_recording
    global recording_index
    global frames_queued
    global frames_dropped

    print("Acquisition thread started.")

    while not stop_event.is_set():

        try:
            grab_result = camera.RetrieveResult(
                1000,
                pylon.TimeoutHandling_ThrowException
            )

        except Exception as error:

            if not stop_event.is_set():
                print("Acquisition error:", error)

            continue

        try:

            if not grab_result.GrabSucceeded():
                continue

            # Convert image to BGR
            image = converter.Convert(grab_result)
            frame = image.GetArray()

            # Update latest frame for display
            with latest_lock:
                latest_frame = frame.copy()

            # Check whether burst recording is active
            with recording_lock:

                if is_recording:

                    now = time.perf_counter()

                    if now < recording_end:

                        filename = os.path.join(
                            recording_folder,
                            f"frame_{recording_index:05d}.jpg"
                        )

                        recording_index += 1

                        try:

                            # Copy frame into the saving queue
                            save_queue.put_nowait(
                                (filename, frame.copy())
                            )

                            frames_queued += 1

                        except queue.Full:

                            # Do not block camera acquisition
                            frames_dropped += 1

                    else:

                        is_recording = False

        finally:
            grab_result.Release()

    print("Acquisition thread stopped.")


# ============================================================
# IMAGE SAVING THREAD
# ============================================================

def saving_loop():

    print("Saving thread started.")

    while True:

        item = save_queue.get()

        try:

            if item is None:
                break

            filename, frame = item

            success = cv2.imwrite(
                filename,
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if not success:
                print("Could not save:", filename)

        except Exception as error:

            print("Saving error:", error)

        finally:
            save_queue.task_done()

    print("Saving thread stopped.")


# ============================================================
# BURST RECORDING
# ============================================================

def start_burst():

    global is_recording
    global recording_end
    global recording_folder
    global recording_index
    global frames_queued
    global frames_dropped
    global last_burst_reported

    with recording_lock:

        if is_recording:
            print("A burst is already running.")
            return

        timestamp = datetime.datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        recording_folder = os.path.join(
            BURST_FOLDER,
            timestamp
        )

        os.makedirs(recording_folder, exist_ok=True)

        recording_index = 0
        frames_queued = 0
        frames_dropped = 0

        recording_end = time.perf_counter() + BURST_DURATION

        is_recording = True
        last_burst_reported = False

    print("\n========== BURST STARTED ==========")
    print("Duration:", BURST_DURATION, "seconds")
    print("Folder:", recording_folder)


def check_burst_status():

    global last_burst_reported

    with recording_lock:

        active = is_recording
        queued = frames_queued
        dropped = frames_dropped
        folder = recording_folder

    if not active and not last_burst_reported and folder is not None:

        print("\n========== BURST FINISHED ==========")
        print("Frames queued:", queued)
        print("Frames dropped:", dropped)
        print("Folder:", folder)

        if queued + dropped > 0:

            fps = (queued + dropped) / BURST_DURATION
            print("Approximate acquisition rate:", round(fps, 2), "FPS")

        if dropped > 0:
            print("WARNING: Some frames could not be queued.")

        last_burst_reported = True


# ============================================================
# MANUAL IMAGE SAVING
# ============================================================

def save_image():

    if is_frozen:
        frame = frozen_frame
    else:
        with latest_lock:
            frame = latest_frame

    if frame is None:
        print("No image available.")
        return

    os.makedirs(IMAGE_FOLDER, exist_ok=True)

    timestamp = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = os.path.join(
        IMAGE_FOLDER,
        f"image_{timestamp}.png"
    )

    cv2.imwrite(filename, frame)

    print("Image saved:", filename)


# ============================================================
# CALIBRATION
# ============================================================

def calibrate():

    global pixels_per_mm

    if not is_frozen:
        print("Freeze an image first using SPACE.")
        return

    if len(points) != 2:
        print("Select exactly two points.")
        return

    pixel_distance = np.linalg.norm(
        np.array(points[0]) - np.array(points[1])
    )

    if pixel_distance <= 0:
        print("Invalid pixel distance.")
        return

    print("\n========== CALIBRATION ==========")
    print("Pixel distance:", round(pixel_distance, 2))

    try:

        real_distance = float(
            input("Enter real distance in mm: ")
        )

        if real_distance <= 0:
            print("Distance must be positive.")
            return

    except ValueError:

        print("Invalid value.")
        return

    pixels_per_mm = pixel_distance / real_distance

    calibration_data = {
        "pixels_per_mm": pixels_per_mm,
        "pixel_distance": pixel_distance,
        "reference_distance_mm": real_distance,
        "camera_model": camera_model,
        "date": datetime.datetime.now().isoformat()
    }

    with open(CALIBRATION_FILE, "w") as file:
        json.dump(calibration_data, file, indent=4)

    print("\nCalibration completed!")
    print("Scale:", round(pixels_per_mm, 3), "px/mm")
    print("Saved to:", CALIBRATION_FILE)


# ============================================================
# MOUSE CALLBACK
# ============================================================

def mouse_callback(event, x, y, flags, param):

    global points

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if not is_frozen:
        return

    if len(points) >= 2:
        return

    original_x = int(x / scale_x)
    original_y = int(y / scale_y)

    frame_height, frame_width = frozen_frame.shape[:2]

    original_x = max(0, min(original_x, frame_width - 1))
    original_y = max(0, min(original_y, frame_height - 1))

    points.append((original_x, original_y))

    print("Point selected:", original_x, original_y)


# ============================================================
# EXPOSURE CONTROL
# ============================================================

def change_exposure(delta):

    current = camera.ExposureTime.GetValue()

    minimum = camera.ExposureTime.GetMin()
    maximum = camera.ExposureTime.GetMax()

    new_exposure = max(
        minimum,
        min(current + delta, maximum)
    )

    camera.ExposureTime.SetValue(new_exposure)

    print("Exposure:", camera.ExposureTime.GetValue(), "us")


# ============================================================
# DISPLAY
# ============================================================

def display_image(frame):

    global scale_x
    global scale_y

    height, width = frame.shape[:2]

    display_height = int(
        height * DISPLAY_WIDTH / width
    )

    display = cv2.resize(
        frame,
        (DISPLAY_WIDTH, display_height),
        interpolation=cv2.INTER_AREA
    )

    scale_x = DISPLAY_WIDTH / width
    scale_y = display_height / height

    # Draw calibration points
    for point in points:

        x = int(point[0] * scale_x)
        y = int(point[1] * scale_y)

        cv2.circle(
            display,
            (x, y),
            6,
            (0, 0, 255),
            -1
        )

    # Draw calibration line
    if len(points) == 2:

        p1 = (
            int(points[0][0] * scale_x),
            int(points[0][1] * scale_y)
        )

        p2 = (
            int(points[1][0] * scale_x),
            int(points[1][1] * scale_y)
        )

        cv2.line(
            display,
            p1,
            p2,
            (0, 255, 0),
            2
        )

    # Camera status
    status = "FROZEN" if is_frozen else "LIVE"

    cv2.putText(
        display,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 165, 255) if is_frozen else (0, 255, 0),
        2
    )

    # Exposure
    exposure = camera.ExposureTime.GetValue()

    cv2.putText(
        display,
        f"Exposure: {exposure:.0f} us",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Calibration
    if pixels_per_mm is not None:

        cv2.putText(
            display,
            f"Scale: {pixels_per_mm:.3f} px/mm",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Recording indicator
    with recording_lock:
        recording = is_recording
        end_time = recording_end

    if recording:

        remaining = max(
            0,
            end_time - time.perf_counter()
        )

        cv2.putText(
            display,
            f"RECORDING: {remaining:.1f}s",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    return display


# ============================================================
# MAIN
# ============================================================

def main():

    global frozen_frame
    global is_frozen

    acquisition_thread = None
    saving_thread = None

    try:

        os.makedirs(BURST_FOLDER, exist_ok=True)
        os.makedirs(IMAGE_FOLDER, exist_ok=True)

        initialize_camera()

        # Start saving thread
        saving_thread = threading.Thread(
            target=saving_loop,
            daemon=True
        )

        saving_thread.start()

        # Start acquisition thread
        acquisition_thread = threading.Thread(
            target=acquisition_loop,
            daemon=True
        )

        acquisition_thread.start()

        # Open display window
        window_name = "Basler Camera - Inspection"

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, mouse_callback)

        print("\n========== CONTROLS ==========")
        print("SPACE : Freeze / Resume display")
        print("B     : Record next 3 seconds")
        print("S     : Save current image")
        print("C     : Calibrate")
        print("R     : Reset calibration points")
        print("+/-   : Adjust exposure")
        print("Q     : Quit")
        print("==============================\n")

        while True:

            # Get latest frame
            if is_frozen:

                frame = frozen_frame

            else:

                with latest_lock:
                    frame = latest_frame

            if frame is not None:

                display = display_image(frame)

                cv2.imshow(window_name, display)

            # Check if burst has finished
            check_burst_status()

            key = cv2.waitKey(1) & 0xFF

            # Freeze / Resume display
            if key == ord(' '):

                if not is_frozen:

                    with latest_lock:

                        if latest_frame is not None:
                            frozen_frame = latest_frame.copy()
                            is_frozen = True

                            print("Display frozen.")

                else:

                    is_frozen = False
                    frozen_frame = None

                    print("Display resumed.")

            # Burst recording
            elif key == ord('b'):

                start_burst()

            # Manual image saving
            elif key == ord('s'):

                save_image()

            # Calibration
            elif key == ord('c'):

                calibrate()

            # Reset points
            elif key == ord('r'):

                points.clear()
                print("Calibration points reset.")

            # Increase exposure
            elif key in [ord('+'), ord('=')]:

                change_exposure(EXPOSURE_STEP)

            # Decrease exposure
            elif key in [ord('-'), ord('_')]:

                change_exposure(-EXPOSURE_STEP)

            # Quit
            elif key == ord('q'):

                break

    finally:

        print("\nStopping camera...")

        stop_event.set()

        if camera is not None and camera.IsGrabbing():
            camera.StopGrabbing()

        if acquisition_thread is not None:
            acquisition_thread.join(timeout=3)

        # Wait until all queued images have been saved
        print("Waiting for image saving to finish...")
        save_queue.join()

        # Stop saving thread
        if saving_thread is not None:

            save_queue.put(None)
            saving_thread.join(timeout=5)

        if camera is not None and camera.IsOpen():
            camera.Close()

        cv2.destroyAllWindows()

        print("Camera closed.")


if __name__ == "__main__":
    main()
