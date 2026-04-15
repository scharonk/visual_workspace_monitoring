import pyrealsense2 as rs
import numpy as np


def list_realsense_devices():
    """
    Liefert alle angeschlossenen RealSense-Geräte mit Name und Seriennummer.
    """
    context = rs.context()
    devices = []
    for device in context.query_devices():
        devices.append({
            "name": device.get_info(rs.camera_info.name),
            "serial": device.get_info(rs.camera_info.serial_number),
        })
    return devices


def _find_color_sensor(device):
    """
    Findet den RGB-/Color-Sensor eines RealSense-Geräts.
    """
    for sensor in device.query_sensors():
        if not sensor.supports(rs.camera_info.name):
            continue
        sensor_name = sensor.get_info(rs.camera_info.name).lower()
        if "rgb" in sensor_name or "color" in sensor_name:
            return sensor

    sensors = device.query_sensors()
    return sensors[0] if sensors else None


def _find_depth_sensor(device):
    """
    Findet den Depth-/Stereo-Sensor eines RealSense-Geraets.
    """
    for sensor in device.query_sensors():
        if not sensor.supports(rs.camera_info.name):
            continue
        sensor_name = sensor.get_info(rs.camera_info.name).lower()
        if "depth" in sensor_name or "stereo" in sensor_name:
            return sensor

    sensors = device.query_sensors()
    return sensors[0] if sensors else None


def _set_sensor_option_if_supported(sensor, option, value):
    """
    Setzt eine Sensor-Option nur dann, wenn sie vom Sensor unterstützt wird.
    """
    if sensor is not None and sensor.supports(option):
        sensor.set_option(option, value)


def _configure_color_sensor(profile, enable_auto_exposure=True, enable_auto_white_balance=True):
    """
    Aktiviert optionale Auto-Settings auf dem Color-Sensor.
    """
    color_sensor = _find_color_sensor(profile.get_device())
    if enable_auto_exposure:
        _set_sensor_option_if_supported(color_sensor, rs.option.enable_auto_exposure, 1)
        # _set_sensor_option_if_supported(color_sensor, rs.option.exposure, 10)  # Optional: Startwert für Belichtungszeit
    if enable_auto_white_balance:
        _set_sensor_option_if_supported(color_sensor, rs.option.enable_auto_white_balance, 1)


def _configure_depth_sensor(profile, enable_depth_auto_exposure=True):
    """
    Aktiviert optionale Auto-Settings auf dem Depth-Sensor.
    """
    if not enable_depth_auto_exposure:
        return

    depth_sensor = _find_depth_sensor(profile.get_device())
    _set_sensor_option_if_supported(depth_sensor, rs.option.enable_auto_exposure, 1)


def apply_color_sensor_options(profile, options):
    """
    Setzt beliebige Color-Sensor-Optionen aus einem Dict, z.B. exposure/gain/white_balance.
    Schluessel muessen den RealSense-Optionen ohne Prefix entsprechen, z.B. "exposure".
    """
    if not options:
        return

    color_sensor = _find_color_sensor(profile.get_device())
    if color_sensor is None:
        return

    for option_name, value in options.items():
        if not hasattr(rs.option, option_name):
            continue
        option_enum = getattr(rs.option, option_name)
        _set_sensor_option_if_supported(color_sensor, option_enum, float(value))


def apply_depth_sensor_options(profile, options):
    """
    Setzt beliebige Depth-Sensor-Optionen aus einem Dict, z.B. exposure/gain.
    Schluessel muessen den RealSense-Optionen ohne Prefix entsprechen.
    """
    if not options:
        return

    depth_sensor = _find_depth_sensor(profile.get_device())
    if depth_sensor is None:
        return

    for option_name, value in options.items():
        if not hasattr(rs.option, option_name):
            continue
        option_enum = getattr(rs.option, option_name)
        _set_sensor_option_if_supported(depth_sensor, option_enum, float(value))


def create_realsense_pipeline(
    serial_number=None,
    width=1920,
    height=1080,
    fps=30,
    enable_auto_exposure=True,
    enable_auto_white_balance=True,
    color_options=None,
    enable_depth=False,
    enable_depth_auto_exposure=True,
    depth_options=None,
):
    """
    Startet eine RealSense-Pipeline mit einem RGB-Stream (optional + Depth).
    Gibt (pipeline, profile) zurück, damit wir später die Intrinsics aus dem Profil holen können.
    """
    pipeline = rs.pipeline()
    config = rs.config()

    if serial_number is not None:
        config.enable_device(serial_number)

    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    if enable_depth:
        # Use 0/0/0 so the SDK selects the best supported depth resolution.
        config.enable_stream(rs.stream.depth, 0, 0, rs.format.z16, 0)

    profile = pipeline.start(config)
    _configure_color_sensor(
        profile,
        enable_auto_exposure=enable_auto_exposure,
        enable_auto_white_balance=enable_auto_white_balance,
    )
    apply_color_sensor_options(profile, color_options)
    if enable_depth:
        _configure_depth_sensor(
            profile,
            enable_depth_auto_exposure=enable_depth_auto_exposure,
        )
        apply_depth_sensor_options(profile, depth_options)
    return pipeline, profile


def get_color_frame(pipeline):
    """
    Holt ein RGB-Frame aus der Pipeline und gibt es als NumPy-Array (BGR) zurück.
    """
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
    if not color_frame:
        return None
    color_image = np.asanyarray(color_frame.get_data())
    return color_image


def get_color_intrinsics(profile):
    """
    Liest die Intrinsics (fx, fy, ppx, ppy, Distortion, Bildgröße) für den Color-Stream aus.
    """
    color_stream = profile.get_stream(rs.stream.color)
    color_profile = color_stream.as_video_stream_profile()
    intr = color_profile.get_intrinsics()
    return intr


def intrinsics_to_opencv(intr):
    """
    Wandelt RealSense-Intrinsics in OpenCV camera_matrix und dist_coeffs um.
    """
    camera_matrix = np.array([
        [intr.fx, 0,        intr.ppx],
        [0,       intr.fy,  intr.ppy],
        [0,       0,        1       ]
    ], dtype=np.float32)

    dist_coeffs = np.array(intr.coeffs, dtype=np.float32)  # rs.intrinsics.coeffs -> Liste

    return camera_matrix, dist_coeffs


def debug_print_intrinsics(intr):
    """
    Optionaler Helper, um die Intrinsics einmal zu loggen.
    """
    print("=== RealSense Color Intrinsics ===")
    print(f"  width x height : {intr.width} x {intr.height}")
    print(f"  fx, fy         : {intr.fx:.3f}, {intr.fy:.3f}")
    print(f"  ppx, ppy       : {intr.ppx:.3f}, {intr.ppy:.3f}")
    print(f"  coeffs         : {intr.coeffs}")


def create_depth_aligner():
    """
    Erstellt einen Aligner, der Depth-Frames in den Color-Frame-Koordinatenraum projiziert.
    Muss einmal pro Kamera erstellt und bei jedem Frame wiederverwendet werden.
    """
    return rs.align(rs.stream.color)


def get_aligned_frames(pipeline, aligner):
    """
    Liefert (color_image_ndarray, depth_frame) mit Tiefe ausgerichtet auf den Color-Frame.
    Gibt (None, None) zurück, falls ein Frame fehlt.
    """
    frames = pipeline.wait_for_frames()
    aligned = aligner.process(frames)
    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()
    if not color_frame or not depth_frame:
        return None, None
    return np.asanyarray(color_frame.get_data()), depth_frame


def pixel_to_3d(u, v, depth_frame, rs_intr):
    """
    Reprojects einen Pixel (u, v) anhand des Tiefenwerts in 3D-Kamerakoordinaten.

    Returns:
        np.ndarray([X, Y, Z], float32) in Metern im Kamerakoordinatensystem,
        oder None wenn kein Tiefenwert vorliegt.
    """
    d = depth_frame.get_distance(int(u), int(v))
    if d == 0.0:
        return None
    point = rs.rs2_deproject_pixel_to_point(rs_intr, [float(u), float(v)], d)
    return np.array(point, dtype=np.float32)
