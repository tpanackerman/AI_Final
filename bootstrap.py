import json
import torch
import sys
from pathlib import Path

# Import các class cần thiết
from utils.camera import CamThread
from classes.structures import CamInfo

def bootstrap(config_path):
    """
    Đọc config, khởi tạo camera threads và các biến cấu trúc dữ liệu.
    """
    print(f"[INFO] Loading config from {config_path}")
    
    # 1. Đọc file JSON
    if not Path(config_path).exists():
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = json.load(f)

    # 2. Lấy thông số chung
    # Mặc định 640 nếu không có trong config
    image_size = config_data.get("image_size", 640) 
    
    # Lấy danh sách class (items)
    classes = config_data.get("classes", [])
    
    # 3. Chọn thiết bị (GPU/CPU)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] Running on device: {device}")

    # 4. Khởi tạo Cameras và Threads
    cameras = {}      # Chứa object CamInfo (logic)
    cam_threads = {}  # Chứa object CamThread (đọc ảnh)

    # Config camera thường nằm trong key "cameras"
    # Cấu trúc JSON dự kiến:
    # {
    #    "cameras": {
    #       "cam_1": {
    #           "rtsp": "rtsp://...",
    #           "slots": {"slot_1": "itemA", "slot_2": "itemB"}
    #       }
    #    }
    # }
    
    config_cams = config_data.get("cameras", {})

    for cam_name, cam_conf in config_cams.items():
        rtsp_url = cam_conf.get("rtsp", 0) # Mặc định 0 là webcam nếu thiếu rtsp
        slot_config = cam_conf.get("slots", {})
        
        # Khởi tạo Logic Info
        cameras[cam_name] = CamInfo(cam_id=cam_name, slot_config=slot_config)
        
        # Khởi tạo Thread đọc ảnh
        # Lưu ý: buffer_size=1 để giảm delay
        cam_threads[cam_name] = CamThread(rtsp_url=rtsp_url, cam_name=cam_name, buffer_size=1)
        print(f"[INFO] Initialized {cam_name} with {len(slot_config)} slots.")

    return image_size, classes, cameras, cam_threads, device