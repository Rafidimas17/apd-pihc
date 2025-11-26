import cv2
import logging
import threading
import time
import os
import uuid
from datetime import datetime
import numpy as np
from database.database import DatabaseConnection
from database import FaceDatabase
from models import SCRFD, ArcFace
from models.ppe_detector import PPEDetector
from ultralytics import YOLO

class VideoProcessor:
    def __init__(self, face_db: FaceDatabase, capture_dir: str = "./captures"):
        self.face_db = face_db
        self.detector = SCRFD("./weights/det_10g.onnx", input_size=(640, 640), conf_thres=0.5)
        self.recognizer = ArcFace("./weights/w600k_mbf.onnx")
        self.ppe_detector = PPEDetector("./weights/best.pt", conf_thres=0.5)
        self.tracker = YOLO("./weights/yolov8n.pt")
        self.face_db.set_recognizer(self.recognizer)
        self.streams = {}
        self.running = True
        self.capture_dir = capture_dir
        self.last_capture = {}  # Track captured person IDs
        os.makedirs(capture_dir, exist_ok=True)
        
    def get_rtsp_url(self, device):
        """Build RTSP URL from device info"""
        return f"rtsp://{device['username']}:{device['password']}@{device['ip_address']}:{device['port']}/stream"
    
    def save_incident(self, nik, device_id, image_path, ppe_status):
        """Save incident to database"""
        try:
            with DatabaseConnection() as db:                
                face_id = None
                company = None
                is_valid = None
                
                if nik != "Unknown":
                    query = "SELECT id, company FROM faces WHERE nik = %s AND deleted_at IS NULL LIMIT 1"
                    result = db.fetchone(query, (nik,))
                    if result:
                        face_id = result['id']
                        company = result['company']
                        is_valid = True
                
                # Insert incident
                incident_uuid = str(uuid.uuid4())
                now = datetime.now()
                
                query = """
                    INSERT INTO incident (
                        uuid, faces_id, device_id, helmet, vest, wearpack, head, person,
                        company, is_valid, record_time, created_by, image_path, created_at, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """
                db.execute(query, (
                    incident_uuid, face_id, device_id,
                    ppe_status['helmet'], ppe_status['vest'], ppe_status['wearpack'],
                    ppe_status['head'], ppe_status['person'],
                    company, is_valid, now, '1', image_path, now, now
                ))
                
                logging.info(f"Incident saved: {nik} at device {device_id}")
                
        except Exception as e:
            logging.error(f"Error saving incident: {e}")
    
    def process_frame(self, frame, device_id):
        """Process single frame for face recognition, PPE, and person tracking"""
        try:
            # 1. Track persons
            person_boxes = {}
            track_results = self.tracker.track(frame, persist=True, classes=[0], verbose=False)
            if track_results and len(track_results) > 0:
                boxes = track_results[0].boxes
                if boxes is not None and boxes.id is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                        track_id = int(box.id[0].cpu().numpy())
                        conf = float(box.conf[0].cpu().numpy())
                        
                        person_boxes[track_id] = (x1, y1, x2, y2)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
                        cv2.putText(frame, f"ID:{track_id}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            
            # 2. Detect PPE
            ppe_detections = self.ppe_detector.detect(frame)
            frame = self.ppe_detector.draw_detections(frame, ppe_detections)
            
            # 3. Detect and recognize faces
            bboxes, kpss = self.detector.detect(frame, max_num=0)
            
            if len(bboxes) > 0:
                results = self.face_db.recognize_faces(frame, kpss, threshold=0.4)
                
                for bbox, (nik, similarity) in zip(bboxes, results):
                    x1, y1, x2, y2, conf = bbox.astype(int)
                    face_center_x = (x1 + x2) // 2
                    face_center_y = (y1 + y2) // 2
                    
                    # Find person bbox containing this face
                    person_bbox = None
                    person_track_id = None
                    for track_id, (px1, py1, px2, py2) in person_boxes.items():
                        if px1 <= face_center_x <= px2 and py1 <= face_center_y <= py2:
                            person_bbox = (px1, py1, px2, py2)
                            person_track_id = track_id
                            break
                    
                    # Check PPE status near face
                    ppe_status = {'helmet': False, 'vest': False, 'wearpack': False, 'head': False, 'person': False}
                    
                    if person_bbox:
                        ppe_status['person'] = True
                    
                    for det in ppe_detections:
                        dx1, dy1, dx2, dy2 = det['bbox']
                        det_center_x = (dx1 + dx2) // 2
                        det_center_y = (dy1 + dy2) // 2
                        
                        # Check if PPE is near face (within 100px)
                        if abs(det_center_x - face_center_x) < 100 and abs(det_center_y - face_center_y) < 100:
                            if det['class_name'] == 'helmet':
                                ppe_status['helmet'] = True
                            elif det['class_name'] == 'vest':
                                ppe_status['vest'] = True
                            elif det['class_name'] == 'head':
                                ppe_status['head'] = True
                    
                    if nik != "Unknown":
                        color = (0, 255, 0)
                        label = f"{nik} ({similarity:.2f})"
                        
                        # Capture if person detected (only once per track_id)
                        if person_bbox and person_track_id is not None:
                            capture_key = f"{device_id}_{nik}_{person_track_id}"
                            if capture_key not in self.last_capture:
                                px1, py1, px2, py2 = person_bbox
                                person_crop = frame[py1:py2, px1:px2]
                                timestamp = time.strftime("%Y%m%d_%H%M%S")
                                filename = f"{self.capture_dir}/{nik}_ID{person_track_id}_{timestamp}.jpg"
                                cv2.imwrite(filename, person_crop)
                                logging.info(f"Captured: {filename}")
                                
                                # Save to incident table
                                self.save_incident(nik, device_id, filename, ppe_status)
                                
                                self.last_capture[capture_key] = time.time()
                    else:
                        color = (0, 0, 255)
                        label = "Unknown"
                        
                        # Capture Unknown if person AND head detected (only once per track_id)
                        if person_bbox and ppe_status['head'] and person_track_id is not None:
                            capture_key = f"{device_id}_Unknown_{person_track_id}"
                            if capture_key not in self.last_capture:
                                px1, py1, px2, py2 = person_bbox
                                person_crop = frame[py1:py2, px1:px2]
                                timestamp = time.strftime("%Y%m%d_%H%M%S")
                                filename = f"{self.capture_dir}/Unknown_ID{person_track_id}_{timestamp}.jpg"
                                cv2.imwrite(filename, person_crop)
                                logging.info(f"Captured unknown: {filename}")
                                
                                # Save to incident table
                                self.save_incident("Unknown", device_id, filename, ppe_status)
                                
                                self.last_capture[capture_key] = time.time()
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            return frame
            
        except Exception as e:
            logging.error(f"Error processing frame for device {device_id}: {e}")
            return frame
    
    def stream_worker(self, device):
        """Worker thread for single RTSP stream"""
        device_id = device['id']
        rtsp_url = self.get_rtsp_url(device)
        
        logging.info(f"Starting stream for device {device_id}: {device['area']}")
        
        cap = cv2.VideoCapture(rtsp_url)
        retry_count = 0
        max_retries = 5
        
        while self.running:
            if not cap.isOpened():
                if retry_count < max_retries:
                    logging.warning(f"Reconnecting to device {device_id}... ({retry_count+1}/{max_retries})")
                    cap = cv2.VideoCapture(rtsp_url)
                    retry_count += 1
                    time.sleep(5)
                    continue
                else:
                    logging.error(f"Failed to connect to device {device_id} after {max_retries} retries")
                    break
            
            ret, frame = cap.read()
            if not ret:
                logging.warning(f"Failed to read frame from device {device_id}")
                cap.release()
                retry_count += 1
                time.sleep(2)
                continue
            
            retry_count = 0
            
            # Process frame
            processed_frame = self.process_frame(frame, device_id)
            
            # Store frame for display
            self.streams[device_id] = {
                'frame': processed_frame,
                'device': device,
                'timestamp': time.time()
            }
            
            time.sleep(0.03)  # ~30 FPS
        
        cap.release()
        logging.info(f"Stream stopped for device {device_id}")
    
    def start(self):
        """Start processing all devices from database"""
        try:
            with DatabaseConnection() as db:
                query = "SELECT * FROM devices WHERE deleted_at IS NULL"
                devices = db.fetchall(query)
                
                if not devices:
                    logging.warning("No devices found in database")
                    return
                
                logging.info(f"Starting {len(devices)} video streams...")
                
                # Start thread for each device
                for device in devices:
                    thread = threading.Thread(target=self.stream_worker, args=(device,), daemon=True)
                    thread.start()
                
        except Exception as e:
            logging.error(f"Error starting video processor: {e}")
    
    # show display frame
    def get_display_frame(self):
        """Get combined frame for display"""
        if not self.streams:
            # Return blank frame if no streams
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "No active streams", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            return blank
        
        frames = []
        for device_id, stream_data in self.streams.items():
            frame = stream_data['frame'].copy()
            device = stream_data['device']
            
            # Add device info overlay
            cv2.putText(frame, f"{device['area']} - {device['company']}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            frames.append(frame)
        
        # Arrange frames in grid
        if len(frames) == 1:
            return frames[0]
        elif len(frames) == 2:
            return np.hstack(frames)
        else:
            # Create grid for multiple streams
            rows = []
            for i in range(0, len(frames), 2):
                if i + 1 < len(frames):
                    rows.append(np.hstack([frames[i], frames[i+1]]))
                else:
                    rows.append(frames[i])
            return np.vstack(rows)
    
    def stop(self):
        """Stop all streams"""
        self.running = False
