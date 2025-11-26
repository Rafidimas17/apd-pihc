"""
Rebuild FAISS index from database (exclude deleted faces).
Run this after deleting faces from database.
"""

import logging
from database import FaceDatabase
from utils.logging import setup_logging

setup_logging(log_to_file=True)


def main():
    logging.info("Starting FAISS index rebuild...")
    
    face_db = FaceDatabase()
    
    if face_db.rebuild_index():
        logging.info("FAISS index rebuilt successfully")
    else:
        logging.error("Failed to rebuild FAISS index")


if __name__ == "__main__":
    main()
