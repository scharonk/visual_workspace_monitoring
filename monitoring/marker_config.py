import json
from copy import deepcopy
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARKER_CONFIG_PATH = PROJECT_ROOT / "configurations" / "aruco_marker_config.json"

DEFAULT_MARKER_CONFIG = {
    "robots": {
        "4": {
            "name": "Opentrons",
            "dict": "DICT_4X4_250",
            "marker_length": 0.04,
            "color": [0, 255, 0],
        },
        "0": {
            "name": "Denso",
            "dict": "DICT_4X4_250",
            "marker_length": 0.04,
            "color": [0, 0, 255],
        },
    },
    "reference_marker": {
        "id": 2,
        "dict": "DICT_4X4_250",
        "marker_length": 0.05,
        "color": [255, 200, 0],
    },
}


def _deep_merge(base, override):
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _normalize_marker(marker, default_id=None):
    normalized = dict(marker)
    if default_id is not None:
        normalized["id"] = int(normalized.get("id", default_id))

    marker_dict = normalized.get("dict", "DICT_4X4_250")
    if isinstance(marker_dict, str):
        normalized["dict_name"] = marker_dict
        normalized["dict"] = getattr(cv2.aruco, marker_dict, cv2.aruco.DICT_4X4_250)
    else:
        normalized["dict_name"] = "DICT_4X4_250"

    normalized["marker_length"] = float(normalized.get("marker_length", 0.05))
    color = normalized.get("color", [0, 255, 0])
    normalized["color"] = tuple(int(channel) for channel in color)
    return normalized


def load_marker_config(config_path=MARKER_CONFIG_PATH):
    config = deepcopy(DEFAULT_MARKER_CONFIG)
    path = Path(config_path)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as handle:
            raw_config = json.load(handle)
        config = _deep_merge(config, raw_config)
    return config


def load_robot_markers(config_path=MARKER_CONFIG_PATH):
    config = load_marker_config(config_path)
    robots = {}
    for marker_id, robot in config.get("robots", {}).items():
        robots[int(marker_id)] = _normalize_marker(robot, default_id=int(marker_id))
    return robots


def load_reference_marker(config_path=MARKER_CONFIG_PATH):
    config = load_marker_config(config_path)
    return _normalize_marker(config.get("reference_marker", {}))