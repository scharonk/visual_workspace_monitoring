import cv2
import numpy as np
import json
from pathlib import Path

from main import (
	ROBOTERS,
	WELLPLATE_CONF,
	detect_robots_pose,
	detect_wellplates,
	load_wellplate_model,
	resize_for_display,
)
from realsense_stream import (
	apply_color_sensor_options,
	create_depth_aligner,
	create_realsense_pipeline,
	debug_print_intrinsics,
	get_aligned_frames,
	get_color_frame,
	get_color_intrinsics,
	intrinsics_to_opencv,
	list_realsense_devices,
	pixel_to_3d,
)

CONFIG_PATH = Path(__file__).with_name("camera_config.json")


DISPLAY_MAX_WIDTH = 1600
DISPLAY_MAX_HEIGHT = 900
REFERENCE_MARKER = {
	"id": 2,
	"dict": cv2.aruco.DICT_4X4_250,
	"marker_length": 0.06,
	"color": (255, 200, 0),
}
INFO_LINE_HEIGHT = 28
INFO_TOP_PADDING = 14
INFO_BOTTOM_PADDING = 12
INFO_MAX_LINES = 8


def build_camera_context(device_info):
	"""
	Initialisiert eine Kamera inklusive Intrinsics und Verarbeitungskontext.
	"""
	camera_settings = get_camera_settings(device_info["serial"])
	stream = camera_settings.get("stream", {})
	pipeline, profile = create_realsense_pipeline(
		serial_number=device_info["serial"],
		width=int(stream.get("width", 1920)),
		height=int(stream.get("height", 1080)),
		fps=int(stream.get("fps", 30)),
		enable_auto_exposure=bool(camera_settings.get("enable_auto_exposure", True)),
		enable_auto_white_balance=bool(camera_settings.get("enable_auto_white_balance", True)),
		enable_depth=True,
	)
	apply_color_sensor_options(profile, camera_settings.get("color_options", {}))
	intr = get_color_intrinsics(profile)
	debug_print_intrinsics(intr)
	camera_matrix, dist_coeffs = intrinsics_to_opencv(intr)

	return {
		"name": device_info["name"],
		"serial": device_info["serial"],
		"pipeline": pipeline,
		"profile": profile,
		"camera_matrix": camera_matrix,
		"dist_coeffs": dist_coeffs,
		"rs_intr": intr,
		"aligner": create_depth_aligner(),
		"reference_pose": None,
	}


def deep_merge(base, override):
	merged = dict(base)
	for key, value in override.items():
		if isinstance(value, dict) and isinstance(merged.get(key), dict):
			merged[key] = deep_merge(merged[key], value)
		else:
			merged[key] = value
	return merged


def load_runtime_config(config_path=CONFIG_PATH):
	"""
	Laedt die Laufzeitkonfiguration aus camera_config.json.
	"""
	if not config_path.exists():
		return {
			"display": {"max_width": DISPLAY_MAX_WIDTH, "max_height": DISPLAY_MAX_HEIGHT},
			"reference_marker": REFERENCE_MARKER,
			"default_camera": {
				"stream": {"width": 1920, "height": 1080, "fps": 30},
				"enable_auto_exposure": True,
				"enable_auto_white_balance": True,
				"color_options": {},
			},
			"cameras": {},
		}

	with config_path.open("r", encoding="utf-8") as handle:
		config = json.load(handle)

	config.setdefault("display", {})
	config.setdefault("reference_marker", {})
	config.setdefault("default_camera", {})
	config.setdefault("cameras", {})
	config["display"] = deep_merge(
		{"max_width": DISPLAY_MAX_WIDTH, "max_height": DISPLAY_MAX_HEIGHT},
		config["display"],
	)
	config["reference_marker"] = deep_merge(REFERENCE_MARKER, config["reference_marker"])
	config["default_camera"] = deep_merge(
		{
			"stream": {"width": 1920, "height": 1080, "fps": 30},
			"enable_auto_exposure": True,
			"enable_auto_white_balance": True,
			"color_options": {},
		},
		config["default_camera"],
	)
	return config


def get_camera_settings(serial):
	default_settings = RUNTIME_CONFIG.get("default_camera", {})
	overrides = RUNTIME_CONFIG.get("cameras", {}).get(serial, {})
	return deep_merge(default_settings, overrides)


def normalize_reference_marker_config(reference_marker):
	normalized = dict(reference_marker)
	marker_dict = normalized.get("dict", cv2.aruco.DICT_4X4_250)
	if isinstance(marker_dict, str):
		normalized["dict"] = getattr(cv2.aruco, marker_dict, cv2.aruco.DICT_4X4_250)
	return normalized


def pose_to_matrix(rvec, tvec):
	rotation_matrix, _ = cv2.Rodrigues(rvec)
	transform = np.eye(4, dtype=np.float32)
	transform[:3, :3] = rotation_matrix
	transform[:3, 3] = np.asarray(tvec, dtype=np.float32).reshape(3)
	return transform


def invert_transform(transform):
	rotation = transform[:3, :3]
	translation = transform[:3, 3]
	inverse = np.eye(4, dtype=np.float32)
	inverse[:3, :3] = rotation.T
	inverse[:3, 3] = -rotation.T @ translation
	return inverse


def transform_point(transform, point):
	homogeneous = np.ones(4, dtype=np.float32)
	homogeneous[:3] = np.asarray(point, dtype=np.float32).reshape(3)
	result = transform @ homogeneous
	return result[:3]


def detect_reference_marker(frame, camera_matrix, dist_coeffs):
	"""
	Schätzt die Pose eines festen Referenzmarkers, der das Weltkoordinatensystem definiert.
	"""
	gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
	marker_dict = cv2.aruco.getPredefinedDictionary(REFERENCE_MARKER["dict"])
	detector = cv2.aruco.ArucoDetector(marker_dict, cv2.aruco.DetectorParameters())
	corners, ids, _ = detector.detectMarkers(gray)

	if ids is None:
		return frame, None

	for marker_corners, marker_id in zip(corners, ids.flatten()):
		if marker_id != REFERENCE_MARKER["id"]:
			continue

		cv2.aruco.drawDetectedMarkers(frame, [marker_corners], np.array([[marker_id]], dtype=np.int32))
		half = REFERENCE_MARKER["marker_length"] / 2
		obj_points = np.array([
			[-half,  half, 0],
			[ half,  half, 0],
			[ half, -half, 0],
			[-half, -half, 0]
		], dtype=np.float32)
		img_points = marker_corners[0].astype(np.float32)
		_, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)
		rvec = rvec.flatten()
		tvec = tvec.flatten()
		cv2.drawFrameAxes(
			frame,
			camera_matrix,
			dist_coeffs,
			rvec,
			tvec,
			REFERENCE_MARKER["marker_length"],
		)
		cv2.putText(
			frame,
			f"Ref ID:{marker_id}",
			(tuple(marker_corners[0][0].astype(int))),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.8,
			REFERENCE_MARKER["color"],
			2,
		)
		return frame, {"rvec": rvec, "tvec": tvec}

	return frame, None


def camera_to_world_transform(reference_pose):
	"""
	Liefert die Transformation vom Kamerakoordinatensystem in das Referenzmarker-/Weltkoordinatensystem.
	"""
	marker_to_camera = pose_to_matrix(reference_pose["rvec"], reference_pose["tvec"])
	return invert_transform(marker_to_camera)


def update_world_coordinates(robots, reference_pose):
	"""
	Transformiert Roboter-Positionen aus dem Kamerakoordinatensystem in das Referenzmarker-System.
	"""
	if reference_pose is None:
		return robots

	world_from_camera = camera_to_world_transform(reference_pose)
	for robot in robots.values():
		robot["tvec_world"] = transform_point(world_from_camera, robot["tvec"])
	return robots


def update_wellplate_world_coordinates(wellplates, reference_pose):
	"""
	Transformiert Wellplate-Positionen aus dem Kamerakoordinatensystem in das Referenzmarker-System.
	Nur Detektionen mit vorhandenem tvec (d.h. gültiger Tiefenwert) werden transformiert.
	"""
	if reference_pose is None:
		return wellplates

	world_from_camera = camera_to_world_transform(reference_pose)
	for wp in wellplates:
		if wp.get("tvec") is not None:
			wp["tvec_world"] = transform_point(world_from_camera, wp["tvec"])
	return wellplates


def build_info_panel(frame_width, lines):
	"""
	Erstellt einen Textbereich unter dem Video-Frame.
	"""
	if len(lines) > INFO_MAX_LINES:
		visible_lines = lines[: INFO_MAX_LINES - 1]
		remaining = len(lines) - (INFO_MAX_LINES - 1)
		visible_lines.append((f"... +{remaining} weitere Zeilen", (80, 80, 80)))
	else:
		visible_lines = lines

	panel_height = INFO_TOP_PADDING + INFO_BOTTOM_PADDING + INFO_MAX_LINES * INFO_LINE_HEIGHT
	panel = np.full((panel_height, frame_width, 3), 240, dtype=np.uint8)

	y = INFO_TOP_PADDING + 18
	for text, color in visible_lines:
		cv2.putText(
			panel,
			text,
			(10, y),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.7,
			color,
			2,
		)
		y += INFO_LINE_HEIGHT

	# Restliche Zeilen als Leerraum behalten, damit die Panel-Hoehe konstant bleibt.

	return panel


def annotate_frame(frame, depth_frame, camera):
	"""
	Führt auf einem Kamerabild dieselbe Auswertung aus wie im Single-Camera-Setup.
	"""
	frame_reference, reference_pose = detect_reference_marker(
		frame.copy(),
		camera["camera_matrix"],
		camera["dist_coeffs"],
	)
	if reference_pose is not None:
		camera["reference_pose"] = reference_pose

	frame_robots, robots = detect_robots_pose(
		frame.copy(),
		camera["camera_matrix"],
		camera["dist_coeffs"],
	)
	robots = update_world_coordinates(robots, camera["reference_pose"])
	frame_wellplate, wellplates = detect_wellplates(
		frame.copy(), MODEL, conf=WELLPLATE_CONF,
		depth_frame=depth_frame, rs_intr=camera["rs_intr"],
	)
	wellplates = update_wellplate_world_coordinates(wellplates, camera["reference_pose"])

	combined = cv2.addWeighted(frame_wellplate, 1.0, frame_robots, 0.5, 0)
	combined = cv2.addWeighted(combined, 1.0, frame_reference, 0.35, 0)

	status = (
		f"{camera['name']} [{camera['serial'][-4:]}] | "
		f"Roboter: {len(robots)}/{len(ROBOTERS)} | Wellplates: {len(wellplates)}"
	)
	info_lines = [(status, (30, 30, 30))]

	ref_status = "Ref: OK" if camera["reference_pose"] is not None else "Ref: not visible"
	info_lines.append(
		(
			ref_status,
			REFERENCE_MARKER["color"] if camera["reference_pose"] is not None else (0, 0, 255),
		)
	)

	for robot_id, robot in robots.items():
		if "tvec_world" not in robot:
			continue
		world = robot["tvec_world"]
		text = f"Robot {robot_id} world=({world[0]:.3f}, {world[1]:.3f}, {world[2]:.3f})m"
		info_lines.append((text, (0, 80, 0)))

	for wp in wellplates[:3]:
		if "tvec_world" in wp:
			world = wp["tvec_world"]
			text = f"{wp['class']} world=({world[0]:.3f}, {world[1]:.3f}, {world[2]:.3f})m"
		else:
			text = f"{wp['class']} @ {wp['center']}"
		info_lines.append((text, (30, 30, 30)))

	info_panel = build_info_panel(combined.shape[1], info_lines)
	return np.vstack([combined, info_panel])


def build_display_grid(frames):
	"""
	Legt zwei Kamerabilder nebeneinander in einer gemeinsamen Vorschau ab.
	"""
	if len(frames) != 2:
		raise ValueError("Dual preview expects exactly two frames")

	left, right = frames
	target_height = min(left.shape[0], right.shape[0])

	if left.shape[0] != target_height:
		left = cv2.resize(
			left,
			(int(left.shape[1] * target_height / left.shape[0]), target_height),
			interpolation=cv2.INTER_AREA,
		)
	if right.shape[0] != target_height:
		right = cv2.resize(
			right,
			(int(right.shape[1] * target_height / right.shape[0]), target_height),
			interpolation=cv2.INTER_AREA,
		)

	return np.hstack([left, right])


def main():
	devices = list_realsense_devices()
	if len(devices) < 2:
		raise RuntimeError("Es wurden weniger als zwei RealSense-Kameras gefunden.")

	selected_devices = devices[:2]
	print("Verwende folgende RealSense-Kameras:")
	for device in selected_devices:
		print(f"  - {device['name']} | Serial: {device['serial']}")

	global MODEL
	global RUNTIME_CONFIG
	global DISPLAY_MAX_WIDTH
	global DISPLAY_MAX_HEIGHT
	global REFERENCE_MARKER

	RUNTIME_CONFIG = load_runtime_config()
	DISPLAY_MAX_WIDTH = int(RUNTIME_CONFIG["display"].get("max_width", DISPLAY_MAX_WIDTH))
	DISPLAY_MAX_HEIGHT = int(RUNTIME_CONFIG["display"].get("max_height", DISPLAY_MAX_HEIGHT))
	REFERENCE_MARKER = normalize_reference_marker_config(
		deep_merge(REFERENCE_MARKER, RUNTIME_CONFIG.get("reference_marker", {}))
	)

	MODEL = load_wellplate_model()

	cameras = [build_camera_context(device) for device in selected_devices]
	window_name = "Sterilbank Dual Camera"
	cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

	try:
		while True:
			processed_frames = []
			for camera in cameras:
				frame, depth_frame = get_aligned_frames(camera["pipeline"], camera["aligner"])
				if frame is None or depth_frame is None:
					break
				processed_frames.append(annotate_frame(frame, depth_frame, camera))

			if len(processed_frames) != len(cameras):
				continue

			combined_view = build_display_grid(processed_frames)
			display_frame = resize_for_display(
				combined_view,
				max_width=DISPLAY_MAX_WIDTH,
				max_height=DISPLAY_MAX_HEIGHT,
			)
			cv2.resizeWindow(window_name, display_frame.shape[1], display_frame.shape[0])
			cv2.imshow(window_name, display_frame)

			key = cv2.waitKey(1) & 0xFF
			if key == ord("q"):
				break

	finally:
		for camera in cameras:
			camera["pipeline"].stop()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	MODEL = None
	RUNTIME_CONFIG = {}
	main()
