import pyrealsense2 as rs

def list_cameras():
    ctx = rs.context()
    if len(ctx.devices) == 0:
        print("Keine RealSense-Kameras gefunden.")
        return

    print("Gefundene RealSense-Kameras:")
    for i, dev in enumerate(ctx.devices):
        name = dev.get_info(rs.camera_info.name)
        serial = dev.get_info(rs.camera_info.serial_number)
        print(f"[{i}] {name}  SN={serial}")

if __name__ == "__main__":
    list_cameras()
