"""
Scheduler to sync face data from external database
"""

import logging
import psycopg2
from psycopg2.extras import RealDictCursor
from database import FaceDatabase
from database.face_db_url import register_face_from_url
from models import SCRFD, ArcFace
from utils.logging import setup_logging
from config import settings

setup_logging(log_to_file=True)


def get_external_faces():
    """
    Fetch face data from external database.
    
    Returns:
        List of face records with id, uuid, name, nik, company, image_path, unit_kerja
    """
    try:
        conn = psycopg2.connect(
            host=settings.DATABASE_HOST_SERVER,
            port=settings.DATABASE_PORT_SERVER,
            database=settings.DATABASE_NAME_SERVER,
            user=settings.DATABASE_USERNAME_SERVER,
            password=settings.DATABASE_PASSWORD_SERVER
        )
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        query = """
            SELECT id, uuid, name, nik, company, image_path, unit_kerja 
            FROM faces 
            WHERE image_path IS NOT NULL
            ORDER BY id
        """
        cursor.execute(query)
        faces = cursor.fetchall()
        
        cursor.close()
        conn.close()
        
        logging.info(f"Fetched {len(faces)} faces from external database")
        return faces
        
    except Exception as e:
        logging.error(f"Failed to fetch from external database: {e}")
        return []


def sync_faces():
    """
    Sync faces from external database to local database.
    """
    logging.info("Starting face synchronization...")
    
    # Initialize models
    detector = SCRFD("./weights/det_10g.onnx", input_size=(640, 640), conf_thres=0.5)
    recognizer = ArcFace("./weights/w600k_mbf.onnx")
    face_db = FaceDatabase()
    
    # Get faces from external database
    external_faces = get_external_faces()
    
    if not external_faces:
        logging.warning("No faces found in external database")
        return
    
    # Process each face
    success_count = 0
    failed_count = 0
    
    for face in external_faces:
        try:
            image_url = face['image_path']
            nik = face['nik']
            name = face['name']
            company = face['company']
            unit_kerja = face['unit_kerja']
            
            logging.info(f"Processing: {name} (NIK: {nik})")
            
            # Register face from URL
            success = register_face_from_url(
                face_db=face_db,
                detector=detector,
                recognizer=recognizer,
                image_url=image_url,
                nik=nik,
                name=name,
                company=company,
                unit_kerja=unit_kerja
            )
            
            if success:
                success_count += 1
            else:
                failed_count += 1
                
        except Exception as e:
            logging.error(f"Error processing face {face.get('nik', 'unknown')}: {e}")
            failed_count += 1
    
    logging.info(f"Synchronization completed: {success_count} success, {failed_count} failed")


if __name__ == "__main__":
    sync_faces()
