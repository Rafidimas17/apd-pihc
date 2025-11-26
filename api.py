from flask import Flask, request, jsonify
import cv2
import numpy as np
import logging
from database.database import DatabaseConnection
from database.face_db import FaceDatabase
from models.scrfd import SCRFD
from models.arcface import ArcFace
from utils.encryption import RSAEncryption

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize models
detector = SCRFD(model_path="./weights/det_10g.onnx")
recognizer = ArcFace(model_path="./weights/w600k_mbf.onnx")
face_db = FaceDatabase()
face_db.set_recognizer(recognizer)
face_db.load()
encryption = RSAEncryption()

@app.route('/api/faces', methods=['POST'])
def add_face():
    try:
        # Validate required fields
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        name = request.form.get('name')
        nik = request.form.get('nik')
        company = request.form.get('company')
        unit_kerja = request.form.get('unit_kerja')
        
        if not all([name, nik, company, unit_kerja]):
            return jsonify({'error': 'Missing required fields: name, nik, company, unit_kerja'}), 400
        
        # Read image file
        file = request.files['image']
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Detect face
        bboxes, kpss = detector.detect(image)
        
        if len(bboxes) == 0:
            return jsonify({'error': 'No face detected in image'}), 400
        
        if len(bboxes) > 1:
            return jsonify({'error': 'Multiple faces detected. Please provide image with single face'}), 400
        
        # Get embedding
        kps = kpss[0]
        embedding = recognizer.get_embedding(image, kps)
        
        # Normalize embedding
        normalized_embedding = embedding / np.linalg.norm(embedding)
        
        # Add to FAISS index (using NIK)
        face_db.add_face(embedding, nik)
        
        # Encrypt embedding (float32 -> float16 -> encrypted bytes)
        compressed_embedding = normalized_embedding.astype(np.float16)
        encrypted_embedding = encryption.encrypt_embedding(compressed_embedding)
        
        # Save to database
        with DatabaseConnection() as db:
            query = """
                INSERT INTO faces (name, nik, company, unit_kerja, embedding, created_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
                RETURNING id
            """
            result = db.execute(query, (name, nik, company, unit_kerja, encrypted_embedding))
            face_id = result.fetchone()['id']
        
        # Save FAISS index to file
        face_db.save_index()
        
        logging.info(f"Successfully added face: {name} (NIK: {nik})")
        
        return jsonify({
            'success': True,
            'message': 'Face added successfully',
            'data': {
                'id': face_id,
                'name': name,
                'nik': nik,
                'company': company,
                'unit_kerja': unit_kerja
            }
        }), 201
        
    except Exception as e:
        logging.error(f"Error adding face: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/faces/rebuild', methods=['POST'])
def rebuild_index():
    try:
        success = face_db.rebuild_index()
        
        if success:
            return jsonify({
                'success': True,
                'message': 'FAISS index rebuilt successfully',
                'total_faces': len(face_db.metadata)
            }), 200
        else:
            return jsonify({
                'success': False,
                'message': 'Failed to rebuild FAISS index'
            }), 500
            
    except Exception as e:
        logging.error(f"Error rebuilding index: {e}")
        return jsonify({'error': str(e)}), 500
