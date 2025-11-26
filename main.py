import threading
import schedule
import time
import logging
import cv2
from flask import Flask
from database import FaceDatabase
from scheduler import sync_faces
from api import app
from video_processor import VideoProcessor
from utils.logging import setup_logging

setup_logging(log_to_file=True)

# Shared instances
face_db = None
video_processor = None

def rebuild_index_job():
    """Job to rebuild FAISS index every 5 minutes"""
    global face_db
    try:
        logging.info("Running scheduled rebuild index...")
        if face_db and face_db.rebuild_index():
            logging.info("Scheduled rebuild completed successfully")
        else:
            logging.warning("Scheduled rebuild failed or no active faces")
    except Exception as e:
        logging.error(f"Error in scheduled rebuild: {e}")

def sync_faces_job():
    """Job to sync faces from external database at 00:00"""
    try:
        logging.info("Running scheduled face sync...")
        sync_faces()
        logging.info("Scheduled face sync completed")
    except Exception as e:
        logging.error(f"Error in scheduled sync: {e}")

def run_scheduler():
    """Run scheduler in background thread"""
    # Schedule rebuild index every 5 minutes
    schedule.every(5).minutes.do(rebuild_index_job)
    
    # Schedule sync faces at 00:00 daily
    schedule.every().day.at("00:00").do(sync_faces_job)
    
    logging.info("Scheduler started: rebuild every 5 minutes, sync at 00:00")
    
    while True:
        schedule.run_pending()
        time.sleep(1)

def run_video_display():
    """Display video streams in window"""
    global video_processor
    
    logging.info("Starting video display...")
    
    while True:
        try:
            frame = video_processor.get_display_frame()
            cv2.imshow("Face Recognition - Multi Stream", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logging.info("Stopping video display...")
                break
        except Exception as e:
            logging.error(f"Error in video display: {e}")
            time.sleep(1)
    
    cv2.destroyAllWindows()
    video_processor.stop()

def run_api():
    """Run Flask API in thread"""
    logging.info("Starting Flask API on port 1234...")
    app.run(host='0.0.0.0', port=1234, debug=False, use_reloader=False)

def main():
    global face_db, video_processor
    
    # Initialize face database
    face_db = FaceDatabase()
    face_db.load()
    
    # Import and set face_db in api module
    import api as api_module
    api_module.face_db = face_db
    
    # Initialize video processor
    video_processor = VideoProcessor(face_db)
    video_processor.start()
    
    # Start scheduler in background thread
    scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
    scheduler_thread.start()
    
    # Start API in background thread
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    
    # Run video display in main thread
    run_video_display()

if __name__ == "__main__":
    main()
