import concurrent.futures
import cv2
import numpy as np
import json
import pyrealsense2 as rs
from pathlib import Path

from marker_config import load_reference_marker, load_robot_markers

from main import (
	WELLPLATE_CONF,
	detect_robots_pose,
	detect_wellplates,
	load_wellplate_model,
	resize_for_display,
)
from realsense_stream import (
	apply_color_sensor_options,
	apply_depth_sensor_options,
	create_depth_aligner,
	create_realsense_pipeline,
	debug_print_intrinsics,
	get_aligned_frames,
	get_color_intrinsics,
	intrinsics_to_opencv,
	list_realsense_devices,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configurations" / "camera_config.json"
SLOT_MAP_PATH = PROJECT_ROOT / "configurations" / "opentrons_slot_map.json"


DISPLAY_MAX_WIDTH = 1600
DISPLAY_MAX_HEIGHT = 900
ROBOTERS = load_robot_markers()
REFERENCE_MARKER = load_reference_marker()
INFO_LINE_HEIGHT = 28
INFO_TOP_PADDING = 14
INFO_BOTTOM_PADDING = 12
INFO_MAX_LINES = 20
OPENTRONS_ROBOT_ID = 4
REFERENCE_DETECTOR = None


def resolve_project_path(path_value):
	path = Path(path_value)
	if path.is_absolute():
		return path
	candidate = (PROJECT_ROOT / path).resolve()
	if candidate.exists():
		return candidate
	return path


def print_exposure_state(profile, serial):
	"""
	Gibt die aktuell wirksamen Exposure-Settings pro Sensor aus.
	"""
	device = profile.get_device()
	print(f"Exposure-Status fuer Kamera {serial}:")
	for sensor in device.query_sensors():
		if not sensor.supports(rs.camera_info.name):
			continue
		sensor_name = sensor.get_info(rs.camera_info.name)
		lower_name = sensor_name.lower()

		if "rgb" in lower_name or "color" in lower_name:
			entries = ["enable_auto_exposure", "auto_exposure_priority", "brightness", "gain", "exposure", "gamma"]
		elif "depth" in lower_name or "stereo" in lower_name:
			entries = [
				"enable_auto_exposure",
				"auto_exposure_limit_toggle",
				"auto_exposure_limit",
				"auto_gain_limit_toggle",
				"auto_gain_limit",
				"gain",
				"exposure",
			]
		else:
			continue

		print(f"  {sensor_name}:")
		for option_name in entries:
			if not hasattr(rs.option, option_name):
				continue
			option_enum = getattr(rs.option, option_name)
			if sensor.supports(option_enum):
				print(f"    {option_name} = {sensor.get_option(option_enum)}")


def load_slot_map(slot_map_path=SLOT_MAP_PATH):
	"""
	Laedt eine Deck-Slot-Map fuer den Opentrons-Roboter.
	"""
	slot_map_path = resolve_project_path(slot_map_path)
	if not slot_map_path.exists():
		print(f"Hinweis: Slot-Map nicht gefunden: {slot_map_path} (Slot-Zuordnung deaktiviert)")
		return None

	with slot_map_path.open("r", encoding="utf-8") as handle:
		slot_map = json.load(handle)

	if not isinstance(slot_map.get("slots"), list):
		print("Hinweis: Slot-Map ungueltig (slots fehlt oder ist keine Liste).")
		return None

	unit_name = str(slot_map.get("frame", {}).get("units", "meters")).strip().lower()
	if unit_name in ("millimeter", "millimeters", "millimetre", "millimetres", "mm"):
		unit_scale = 0.001
	elif unit_name in ("meter", "meters", "metre", "metres", "m"):
		unit_scale = 1.0
	else:
		print(f"Hinweis: Unbekannte Slot-Map-Einheit '{unit_name}', verwende meters.")
		unit_scale = 1.0

	matching = slot_map.setdefault("matching", {})
	if "max_distance_mm" in matching:
		matching["max_distance_m"] = float(matching["max_distance_mm"]) * 0.001
	elif "max_distance_m" in matching:
		matching["max_distance_m"] = float(matching["max_distance_m"])
	else:
		# Default: 25 mm
		matching["max_distance_m"] = 0.025

	use_xy_only = matching.get("use_xy_only", True)
	if isinstance(use_xy_only, str):
		use_xy_only = use_xy_only.strip().lower() not in ("0", "false", "no")
	matching["use_xy_only"] = bool(use_xy_only)

	# Normalisiere Daten fuer die Laufzeit immer in Metern.
	for slot in slot_map["slots"]:
		if "position_mm" in slot:
			slot["position_m"] = np.asarray(slot["position_mm"], dtype=np.float32) * 0.001
		elif "position_m" in slot:
			slot["position_m"] = np.asarray(slot["position_m"], dtype=np.float32) * unit_scale
		else:
			print(f"Hinweis: Slot ohne Position ignoriert: {slot}")
			slot["position_m"] = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)

	return slot_map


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
		enable_depth_auto_exposure=bool(camera_settings.get("enable_depth_auto_exposure", True)),
	)
	apply_color_sensor_options(profile, camera_settings.get("color_options", {}))
	apply_depth_sensor_options(profile, camera_settings.get("depth_options", {}))
	print_exposure_state(profile, device_info["serial"])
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
	config_path = resolve_project_path(config_path)
	if not config_path.exists():
		return {
			"display": {"max_width": DISPLAY_MAX_WIDTH, "max_height": DISPLAY_MAX_HEIGHT},
			"reference_marker": REFERENCE_MARKER,
			"default_camera": {
				"stream": {"width": 1920, "height": 1080, "fps": 30},
				"enable_auto_exposure": True,
				"enable_depth_auto_exposure": True,
				"enable_auto_white_balance": True,
				"color_options": {"auto_exposure_priority": 0, "brightness": -30, "gamma": 200},
				"depth_options": {
					"auto_exposure_limit_toggle": 1,
					"auto_exposure_limit": 8000,
					"auto_gain_limit_toggle": 1,
					"auto_gain_limit": 64,
				},
			},
			"cameras": {},
		}

	print(f"Lade Kamera-Konfiguration: {config_path}")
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
			"enable_depth_auto_exposure": True,
			"enable_auto_white_balance": True,
			"color_options": {"auto_exposure_priority": 0, "brightness": -30, "gamma": 200},
			"depth_options": {
				"auto_exposure_limit_toggle": 1,
				"auto_exposure_limit": 8000,
				"auto_gain_limit_toggle": 1,
				"auto_gain_limit": 64,
			},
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
	corners, ids, _ = REFERENCE_DETECTOR.detectMarkers(gray)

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
	Transformiert den berechneten Wellplate-Mittelpunkt aus dem Kamerakoordinatensystem
	in das Referenzmarker-/Weltkoordinatensystem.
	"""
	if reference_pose is None:
		return wellplates

	world_from_camera = camera_to_world_transform(reference_pose)
	for wp in wellplates:
		center_tvec = wp.get("tvec")
		if center_tvec is not None:
			center_world = transform_point(world_from_camera, center_tvec)
			wp["center_world"] = center_world
			wp["tvec_world"] = center_world
	return wellplates


def assign_wellplates_to_opentrons_slots(wellplates, robots, reference_pose, slot_map):
	"""
	Ordnet Wellplates anhand ihres segmentierten Mittelpunkts dem naechsten Opentrons-Deck-Slot zu.
	Voraussetzung: Referenzmarker sichtbar, Opentrons-Roboter erkannt (oder gecacht) und Slot-Map geladen.
	"""
	global ROBOT_FROM_WORLD_CACHE

	if slot_map is None or reference_pose is None:
		return wellplates

	opentrons = robots.get(OPENTRONS_ROBOT_ID)
	if opentrons is not None:
		world_from_camera = camera_to_world_transform(reference_pose)
		camera_from_robot = pose_to_matrix(opentrons["rvec"], opentrons["tvec"])
		world_from_robot = world_from_camera @ camera_from_robot
		ROBOT_FROM_WORLD_CACHE = invert_transform(world_from_robot)

	if ROBOT_FROM_WORLD_CACHE is None:
		return wellplates

	robot_from_world = ROBOT_FROM_WORLD_CACHE
	matching = slot_map.get("matching", {})
	max_distance = float(matching.get("max_distance_m", 0.025))
	use_xy_only = bool(matching.get("use_xy_only", True))
	slots = slot_map.get("slots", [])
	if not slots:
		return wellplates
	
	for wp in wellplates:
		world_point = wp.get("center_world", wp.get("tvec_world"))
		if world_point is None:
			continue

		center_in_robot = transform_point(robot_from_world, world_point)
		wp["center_robot"] = center_in_robot
		wp["tvec_robot"] = center_in_robot

		best_slot_id = None
		best_distance = None
		for slot in slots:
			slot_position = np.asarray(slot["position_m"], dtype=np.float32)
			if use_xy_only:
				distance = float(np.linalg.norm(center_in_robot[:2] - slot_position[:2]))
			else:
				distance = float(np.linalg.norm(center_in_robot - slot_position))
			if best_distance is None or distance < best_distance:
				best_distance = distance
				best_slot_id = str(slot.get("id"))

		if best_distance is not None and best_distance <= max_distance:
			wp["slot_id"] = best_slot_id
			wp["slot_distance_m"] = best_distance
			wp["slot_source"] = "center"

	return wellplates


def draw_opentrons_slot_positions(frame, camera, slot_map):
	"""
	Projiziert die Deck-Slot-Positionen in das aktuelle Kamerabild.
	Voraussetzung: Referenzmarker sichtbar (oder gecacht), Slot-Map vorhanden
	und eine bekannte Transformation Welt -> Roboter.
	"""
	global ROBOT_FROM_WORLD_CACHE

	if slot_map is None or camera.get("reference_pose") is None or ROBOT_FROM_WORLD_CACHE is None:
		return frame

	slots = slot_map.get("slots", [])
	if not slots:
		return frame

	# Cache ist Robot <- World. Für Slot-Projektion brauchen wir World <- Robot.
	world_from_robot = invert_transform(ROBOT_FROM_WORLD_CACHE)
	reference_pose = camera["reference_pose"]
	rvec = np.asarray(reference_pose["rvec"], dtype=np.float64).reshape(3, 1)
	tvec = np.asarray(reference_pose["tvec"], dtype=np.float64).reshape(3, 1)

	for slot in slots:
		slot_id = str(slot.get("id", "?"))
		slot_position_robot = np.asarray(slot.get("position_m", [0.0, 0.0, 0.0]), dtype=np.float32)
		slot_position_world = transform_point(world_from_robot, slot_position_robot)

		obj = np.asarray(slot_position_world, dtype=np.float64).reshape(1, 1, 3)
		img_pts, _ = cv2.projectPoints(
			obj,
			rvec,
			tvec,
			camera["camera_matrix"],
			camera["dist_coeffs"],
		)

		px = int(img_pts[0, 0, 0])
		py = int(img_pts[0, 0, 1])
		h, w = frame.shape[:2]
		if not (0 <= px < w and 0 <= py < h):
			continue

		cv2.circle(frame, (px, py), 10, (0, 255, 255), 2)
		cv2.circle(frame, (px, py), 3, (0, 255, 255), -1)
		cv2.putText(
			frame,
			f"Deck {slot_id}",
			(px + 12, py - 8),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.55,
			(0, 255, 255),
			2,
		)

	return frame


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
			1.5,
			color,
			2,
		)
		y += INFO_LINE_HEIGHT *2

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
	wellplates = assign_wellplates_to_opentrons_slots(
		wellplates,
		robots,
		camera["reference_pose"],
		SLOT_MAP,
	)

	combined = cv2.addWeighted(frame_wellplate, 1.0, frame_robots, 0.5, 0)
	combined = cv2.addWeighted(combined, 1.0, frame_reference, 0.35, 0)
	if DRAW_DECK_POSITIONS:
		combined = draw_opentrons_slot_positions(combined, camera, SLOT_MAP)

	for wp in wellplates:
		center = wp.get("center")
		if center is None:
			continue
		if "slot_id" in wp:
			cv2.putText(
				combined,
				f"Slot {wp['slot_id']}",
				(center[0] + 12, center[1] - 12),
				cv2.FONT_HERSHEY_SIMPLEX,
				0.7,
				(0, 255, 255),
				2,
			)

	status = (
		f"{camera['name']} [{camera['serial'][-4:]}] | "
		f"Roboter: {len(robots)}/{len(ROBOTERS)}"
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

	for wp in wellplates[:10]:
		center = wp.get("center")
		if "slot_id" in wp:
			text = f"{wp['class']} -> Slot {wp['slot_id']}"
		elif "center_world" in wp:
			world = wp["center_world"]
			text = f"{wp['class']} center={center} world=({world[0]:.3f}, {world[1]:.3f}, {world[2]:.3f})m"
		else:
			text = f"{wp['class']} @ {center}"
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

	global DRAW_DECK_POSITIONS
	selected_devices = devices[:2]
	print("Verwende folgende RealSense-Kameras:")
	for device in selected_devices:
		print(f"  - {device['name']} | Serial: {device['serial']}")

	global MODEL
	global RUNTIME_CONFIG
	global DISPLAY_MAX_WIDTH
	global DISPLAY_MAX_HEIGHT
	global REFERENCE_MARKER
	global SLOT_MAP
	global ROBOT_FROM_WORLD_CACHE
	global REFERENCE_DETECTOR

	RUNTIME_CONFIG = load_runtime_config()
	DISPLAY_MAX_WIDTH = int(RUNTIME_CONFIG["display"].get("max_width", DISPLAY_MAX_WIDTH))
	DISPLAY_MAX_HEIGHT = int(RUNTIME_CONFIG["display"].get("max_height", DISPLAY_MAX_HEIGHT))
	REFERENCE_MARKER = normalize_reference_marker_config(
		deep_merge(REFERENCE_MARKER, RUNTIME_CONFIG.get("reference_marker", {}))
	)
	REFERENCE_DETECTOR = cv2.aruco.ArucoDetector(
		cv2.aruco.getPredefinedDictionary(REFERENCE_MARKER["dict"]),
		cv2.aruco.DetectorParameters(),
	)

	MODEL = load_wellplate_model()
	SLOT_MAP = load_slot_map()

	cameras = [build_camera_context(device) for device in selected_devices]
	window_name = "Sterilbank Dual Camera"
	cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

	executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(cameras))
	try:
		while True:
			frame_pairs = []
			all_ok = True
			for camera in cameras:
				frame, depth_frame = get_aligned_frames(camera["pipeline"], camera["aligner"])
				if frame is None or depth_frame is None:
					all_ok = False
					break
				frame_pairs.append((camera, frame, depth_frame))

			if not all_ok:
				continue

			futures = [
				executor.submit(annotate_frame, frame, depth_frame, camera)
				for camera, frame, depth_frame in frame_pairs
			]
			processed_frames = [f.result() for f in futures]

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
			elif key == ord("d"):
				DRAW_DECK_POSITIONS = not DRAW_DECK_POSITIONS
				state = "ON" if DRAW_DECK_POSITIONS else "OFF"
				print(f"Deck positions: {state}")

	finally:
		executor.shutdown(wait=False)
		for camera in cameras:
			camera["pipeline"].stop()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	MODEL = None
	RUNTIME_CONFIG = {}
	SLOT_MAP = None
	ROBOT_FROM_WORLD_CACHE = None
	DRAW_DECK_POSITIONS = True
	main()
