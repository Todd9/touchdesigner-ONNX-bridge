from onnx_bridge.cameras import DeviceInfo, fourcc_to_str, match_device, ref_from_id
from onnx_bridge.config import CameraRef

PATH_A = r"\\?\usb#vid_31b2&pid_0011&mi_00#7&2a1b&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
PATH_A_OTHER_PORT = r"\\?\usb#vid_31b2&pid_0011&mi_00#7&99ff&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
PATH_B = r"\\?\usb#vid_0fd9&pid_0078&mi_00#8&1c2d&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"


def dev(i, name, path, vid, pid):
    return DeviceInfo(i, name, path, vid, pid)


YOLO = dev(0, "YoloCam S3", PATH_A, 0x31B2, 0x0011)
FACECAM = dev(1, "Elgato Facecam", PATH_B, 0x0FD9, 0x0078)
OBS = dev(2, "OBS Virtual Camera", "", None, None)


def test_exact_path_survives_reorder():
    ref = YOLO.ref()
    reordered = [dev(0, OBS.name, "", None, None), dev(1, FACECAM.name, PATH_B, 0x0FD9, 0x0078),
                 dev(2, "YoloCam S3", PATH_A, 0x31B2, 0x0011)]
    assert match_device(ref, reordered).index == 2


def test_path_match_is_case_insensitive():
    ref = CameraRef(path=PATH_A.upper())
    assert match_device(ref, [FACECAM, YOLO]) is YOLO


def test_moved_usb_port_falls_back_to_vid_pid():
    ref = YOLO.ref()
    moved = dev(3, "YoloCam S3", PATH_A_OTHER_PORT, 0x31B2, 0x0011)
    assert match_device(ref, [FACECAM, moved]) is moved


def test_two_identical_cameras_distinguished_by_path():
    a = dev(0, "YoloCam S3", PATH_A, 0x31B2, 0x0011)
    b = dev(1, "YoloCam S3", PATH_A_OTHER_PORT, 0x31B2, 0x0011)
    assert match_device(b.ref(), [a, b]) is b
    assert match_device(a.ref(), [b, a]) is a


def test_name_only_match():
    assert match_device(CameraRef(name="obs virtual camera"), [YOLO, OBS]) is OBS


def test_missing_camera_returns_none():
    assert match_device(YOLO.ref(), [FACECAM, OBS]) is None
    assert match_device(YOLO.ref(), []) is None


def test_empty_ref_picks_first():
    assert match_device(CameraRef(), [FACECAM, YOLO]) is FACECAM


def test_ref_from_id():
    devices = [YOLO, OBS]
    assert ref_from_id(YOLO.stable_id, devices).vid == 0x31B2
    assert ref_from_id("name:OBS Virtual Camera", devices).name == "OBS Virtual Camera"
    assert ref_from_id("name:Gone Camera", devices).name == "Gone Camera"


def test_fourcc_to_str():
    import cv2

    assert fourcc_to_str(cv2.VideoWriter_fourcc(*"YUY2")) == "YUY2"
    assert fourcc_to_str(0) == ""
