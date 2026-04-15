import pyrealsense2 as rs
import numpy as np


def _find_depth_sensor(device):
    for sensor in device.query_sensors():
        if not sensor.supports(rs.camera_info.name):
            continue
        sensor_name = sensor.get_info(rs.camera_info.name).lower()
        if "depth" in sensor_name or "stereo" in sensor_name:
            return sensor
    sensors = device.query_sensors()
    return sensors[0] if sensors else None

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

profile = pipeline.start(config)
depth_sensor = _find_depth_sensor(profile.get_device())
if depth_sensor is not None and depth_sensor.supports(rs.option.enable_auto_exposure):
    depth_sensor.set_option(rs.option.enable_auto_exposure, 1)

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        center = depth_image[240, 320]
        print(f"Distance at center: {center / 1000:.3f} m")

finally:
    pipeline.stop()
