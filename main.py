import cv2
from pathlib import Path
from ultralytics import YOLO
from concurrent.futures import ThreadPoolExecutor

# Import các module đã tách
from bootstrap import bootstrap
from utils.visual import make_grid, draw_debug_info
from process.logic_processor import process_dual_models
from utils.caculate import resize_frame_full

# --- SETUP PATHS ---
current_file = Path(__file__).resolve()
project_root = current_file.parent
config_file = project_root / "config" / "config.json"
model_slot_path = project_root / "models" / "best.onnx" # Model OBB
model_obj_path = project_root / "models" / "best_ck.onnx"    # Model Detect

# --- BOOTSTRAP ---
# Hàm bootstrap cần trả về dict chứa CamInfo (cameras)
image_size, classes, cameras, cam_threads, device = bootstrap(config_file)

# --- LOAD MODELS ---
print("[INFO] Loading Models...")
# Model 1: Slot Detection (OBB)
model_slot = YOLO(model_slot_path)
# Model 2: Object Detection (Normal)
model_obj = YOLO(model_obj_path)

# Executor cho các tác vụ phụ nếu cần
executor = ThreadPoolExecutor(max_workers=4)

print("[INFO] Ready. Starting loop...")

try:
    while True:
        frames = {}
        resized_frames = {}

        # 1. Đọc Frame từ 4 Camera
        for name, cam in cam_threads.items():
            frame, fps = cam.read()
            if frame is not None:
                frames[name] = frame
                # Resize về kích thước train (ví dụ 640x640)
                # Dùng resize_frame_full để đảm bảo không bị CROP
                resized_frames[name] = resize_frame_full(frame, image_size)

        if len(frames) == 0:
            continue

        cam_names = list(frames.keys())

        # 2. Chạy Inference SONG SONG (Parallel) để giảm lag
        def run_inference_for_camera(name):
            """Chạy cả 2 models cho 1 camera"""
            frame = resized_frames[name]
            
            # Detect Slot (OBB)
            slot_result = model_slot(
                frame, 
                imgsz=image_size, 
                conf=0.6, 
                device=device, 
                verbose=False
            )
            
            # Detect Object (Items)
            obj_result = model_obj(
                frame, 
                imgsz=image_size, 
                conf=0.5, 
                device=device, 
                verbose=False
            )
            
            return (slot_result, obj_result)
        
        # Submit tất cả cameras để chạy SONG SONG
        futures = [executor.submit(run_inference_for_camera, name) for name in cam_names]
        
        # Collect kết quả
        slot_results = []
        obj_results = []
        for future in futures:
            slot_result, obj_result = future.result()
            slot_results.extend(slot_result)
            obj_results.extend(obj_result)

        # 3. Xử lý Logic (Mapping Slot & Item)
        # Hàm này sẽ cập nhật trực tiếp state vào biến `cameras`
        process_dual_models(
            frames=resized_frames,
            slot_results=slot_results,
            object_results=obj_results,
            cameras_info=cameras
        )

        # 4. Vẽ hiển thị (Visual)
        # Duyệt qua resized_frames và vẽ state, box dựa trên `cameras` info
        for name, frame in resized_frames.items():
            cam_info = cameras[name]
            draw_debug_info(frame, cam_info) # Bạn tự viết hàm vẽ dựa trên state

        # 5. Gom ảnh thành Grid
        grid = make_grid(resized_frames)
        cv2.imshow("Checking System - Dual Model", grid)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    print("\n[INFO] Shutting down...")
    for cam in cam_threads.values():
        cam.release()
    executor.shutdown(wait=True)
    cv2.destroyAllWindows()