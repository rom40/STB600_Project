
import cv2
import numpy as np
import json
import os

from pypylon import pylon


# ============================================================
# CONFIGURATION
# ============================================================

EXPOSURE_TIME = 3000  # Microseconds (3 ms)
EXPOSURE_STEP = 500   # Exposure adjustment step

CALIBRATION_FILE = "camera_calibration.json"
IMAGE_FOLDER = "captured_images"

os.makedirs(IMAGE_FOLDER, exist_ok=True)

# Global variables for mouse calibration
calibration_points = []
pixels_per_mm = None


# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def initialize_camera():

    print("Initializing Basler camera...")

    # Get the first available camera
    tl_factory = pylon.TlFactory.GetInstance()
    devices = tl_factory.EnumerateDevices()

    if len(devices) == 0:
        raise RuntimeError("No Basler camera detected!")

    for i, device in enumerate(devices):
        print(f"Camera {i}: {device.GetModelName()} - {device.GetSerialNumber()}")

    camera = pylon.InstantCamera(
        tl_factory.CreateDevice(devices[0])
    )

    camera.Open()

    print("Connected to:", camera.GetDeviceInfo().GetModelName())

    # Disable automatic exposure if supported
    if hasattr(camera, "ExposureAuto"):
        camera.ExposureAuto.SetValue("Off")

    # Disable automatic gain if supported
    if hasattr(camera, "GainAuto"):
        camera.GainAuto.SetValue("Off")

    # Set exposure time
    if hasattr(camera, "ExposureTime"):
        min_exposure = camera.ExposureTime.GetMin()
        max_exposure = camera.ExposureTime.GetMax()

        exposure = np.clip(
            EXPOSURE_TIME,
            min_exposure,
            max_exposure
        )

        camera.ExposureTime.SetValue(float(exposure))

        print(f"Exposure: {exposure} us")

    # Continuous image acquisition
    camera.StartGrabbing(
        pylon.GrabStrategy_LatestImageOnly
    )

    return camera


# ============================================================
# IMAGE ACQUISITION
# ============================================================

def acquire_image(camera, converter):

    grab_result = camera.RetrieveResult(
        5000,
        pylon.TimeoutHandling_ThrowException
    )

    try:
        if grab_result.GrabSucceeded():

            image = converter.Convert(grab_result)
            frame = image.GetArray()

            return frame.copy()

        else:
            print("Image acquisition failed:",
                  grab_result.ErrorDescription)

            return None

    finally:
        grab_result.Release()


# ============================================================
# MOUSE CALIBRATION
# ============================================================

def mouse_callback(event, x, y, flags, param):

    global calibration_points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(calibration_points) < 2:
            calibration_points.append((x, y))

            print(f"Point {len(calibration_points)}: ({x}, {y})")


# ============================================================
# CALIBRATION
# ============================================================

def calibrate_camera():

    global pixels_per_mm
    global calibration_points

    if len(calibration_points) != 2:

        print("Please select exactly two points first.")
        return

    p1 = np.array(calibration_points[0])
    p2 = np.array(calibration_points[1])

    # Distance between selected points in pixels
    pixel_distance = np.linalg.norm(p2 - p1)

    if pixel_distance == 0:
        print("Invalid calibration points.")
        return

    print(f"\nPixel distance: {pixel_distance:.2f} pixels")

    try:
        real_distance = float(
            input("Enter the real distance in mm: ")
        )

        if real_distance <= 0:
            print("Distance must be positive.")
            return

        pixels_per_mm = pixel_distance / real_distance

        calibration_data = {
            "pixel_distance": float(pixel_distance),
            "real_distance_mm": real_distance,
            "pixels_per_mm": float(pixels_per_mm)
        }

        with open(CALIBRATION_FILE, "w") as file:
            json.dump(calibration_data, file, indent=4)

        print("\nCalibration completed!")
        print(f"Scale: {pixels_per_mm:.4f} pixels/mm")
        print(f"Calibration saved to {CALIBRATION_FILE}")

    except ValueError:
        print("Invalid distance.")


# ============================================================
# LOAD PREVIOUS CALIBRATION
# ============================================================

def load_calibration():

    global pixels_per_mm

    if os.path.exists(CALIBRATION_FILE):

        with open(CALIBRATION_FILE, "r") as file:
            data = json.load(file)

        pixels_per_mm = data["pixels_per_mm"]

        print(f"Previous calibration loaded: "
              f"{pixels_per_mm:.4f} pixels/mm")


# ============================================================
# DISPLAY
# ============================================================

def display_information(frame):

    display = frame.copy()

    # Draw calibration points
    for point in calibration_points:

        cv2.circle(
            display,
            point,
            6,
            (0, 0, 255),
            -1
        )

    # Draw calibration line
    if len(calibration_points) == 2:

        cv2.line(
            display,
            calibration_points[0],
            calibration_points[1],
            (0, 255, 0),
            2
        )

    # Display scale
    if pixels_per_mm is not None:

        cv2.putText(
            display,
            f"Scale: {pixels_per_mm:.3f} px/mm",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return display


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    global EXPOSURE_TIME
    global calibration_points

    camera = None

    # Initialize image converter
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    try:

        camera = initialize_camera()

        load_calibration()

        cv2.namedWindow("Basler Camera")
        cv2.setMouseCallback(
            "Basler Camera",
            mouse_callback
        )

        print("\n========== CAMERA CONTROLS ==========")
        print("Left click : Select calibration points")
        print("C          : Calibrate (2 selected points)")
        print("R          : Reset calibration points")
        print("+          : Increase exposure")
        print("-          : Decrease exposure")
        print("S          : Save current image")
        print("Q          : Quit")
        print("=====================================\n")

        image_counter = 0

        while camera.IsGrabbing():

            frame = acquire_image(camera, converter)

            if frame is None:
                continue

            display = display_information(frame)

            cv2.imshow("Basler Camera", display)

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q"):
                break

            # Calibration
            elif key == ord("c"):
                calibrate_camera()

            # Reset points
            elif key == ord("r"):
                calibration_points = []
                print("Calibration points reset.")

            # Increase exposure
            elif key in [ord("+"), ord("=")]:

                new_exposure = min(
                    camera.ExposureTime.GetValue() + EXPOSURE_STEP,
                    camera.ExposureTime.GetMax()
                )

                camera.ExposureTime.SetValue(new_exposure)

                print(f"Exposure: {new_exposure} us")

            # Decrease exposure
            elif key in [ord("-"), ord("_")]:

                new_exposure = max(
                    camera.ExposureTime.GetValue() - EXPOSURE_STEP,
                    camera.ExposureTime.GetMin()
                )

                camera.ExposureTime.SetValue(new_exposure)

                print(f"Exposure: {new_exposure} us")

            # Save image
            elif key == ord("s"):

                filename = os.path.join(
                    IMAGE_FOLDER,
                    f"image_{image_counter:04d}.png"
                )

                cv2.imwrite(filename, frame)

                print(f"Image saved: {filename}")

                image_counter += 1

    except Exception as error:

        print("ERROR:", error)

    finally:

        if camera is not None:

            if camera.IsGrabbing():
                camera.StopGrabbing()

            if camera.IsOpen():
                camera.Close()

        cv2.destroyAllWindows()

        print("Camera disconnected.")


if __name__ == "__main__":
    main()
