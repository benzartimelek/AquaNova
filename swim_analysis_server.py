#!/usr/bin/env python3
"""
Complete AI Swim Analysis Server
Single file solution with Flask backend and OpenCV/MediaPipe analysis
"""

import os
import json
import uuid
import cv2
import numpy as np
import sqlite3
import threading
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string, send_file
from werkzeug.utils import secure_filename
import mediapipe as mp
from typing import Dict, List, Tuple, Any

# Flask app configuration
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max

# Configuration
UPLOAD_FOLDER = 'uploads'
ANNOTATED_FOLDER = 'annotated'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
if not os.path.exists(ANNOTATED_FOLDER):
    os.makedirs(ANNOTATED_FOLDER)

class SwimAnalyzer:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize database
        self.conn = sqlite3.connect('swim_analysis.db', check_same_thread=False)
        cursor = self.conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                video_path TEXT NOT NULL,
                annotated_video_path TEXT,
                status TEXT DEFAULT 'processing',
                results TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        try:
            cursor.execute("ALTER TABLE analyses ADD COLUMN annotated_video_path TEXT")
            print("Added annotated_video_path column to existing database")
        except sqlite3.OperationalError:
            # Column already exists, which is fine
            pass
        
        self.conn.commit()
    
    def analyze_video(self, video_path: str) -> str:
        analysis_id = str(uuid.uuid4())
        
        # Store initial record
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO analyses (id, video_path, status) VALUES (?, ?, ?)",
            (analysis_id, video_path, 'processing')
        )
        self.conn.commit()
        
        try:
            results, annotated_path = self._process_video_with_annotation(video_path, analysis_id)
            cursor.execute(
                "UPDATE analyses SET status = ?, results = ?, annotated_video_path = ? WHERE id = ?",
                ('completed', json.dumps(results), annotated_path, analysis_id)
            )
            self.conn.commit()
        except Exception as e:
            cursor.execute(
                "UPDATE analyses SET status = ? WHERE id = ?",
                ('failed', analysis_id)
            )
            self.conn.commit()
            raise e
        
        return analysis_id
    
    def _process_video_with_annotation(self, video_path: str, analysis_id: str) -> Tuple[Dict[str, Any], str]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup video writer for annotated output
        annotated_path = os.path.join(ANNOTATED_FOLDER, f"{analysis_id}_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(annotated_path, fourcc, fps, (width, height))
        
        frames_data = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            # Create annotated frame
            annotated_frame = frame.copy()
            
            if results.pose_landmarks:
                landmarks = self._extract_landmarks(results.pose_landmarks)
                frame_analysis = self._analyze_frame(landmarks)
                frames_data.append(frame_analysis)
                
                # Draw pose landmarks
                self.mp_drawing.draw_landmarks(
                    annotated_frame, 
                    results.pose_landmarks, 
                    self.mp_pose.POSE_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
                
                # Add analysis overlays
                self._add_analysis_overlays(annotated_frame, landmarks, frame_analysis, width, height)
            else:
                # Add "No pose detected" text
                cv2.putText(annotated_frame, "No pose detected", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Add frame counter
            cv2.putText(annotated_frame, f"Frame: {frame_count}/{total_frames}", 
                       (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            out.write(annotated_frame)
            frame_count += 1
        
        cap.release()
        out.release()
        
        analysis_results = self._aggregate_analysis(frames_data, fps, total_frames)
        return analysis_results, annotated_path
    
    def _add_analysis_overlays(self, frame, landmarks: Dict, analysis: Dict, width: int, height: int):
        # Draw body alignment line
        nose = landmarks['nose']
        left_hip = landmarks['left_hip']
        right_hip = landmarks['right_hip']
        hip_center = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
        
        # Convert normalized coordinates to pixel coordinates
        nose_px = (int(nose[0] * width), int(nose[1] * height))
        hip_px = (int(hip_center[0] * width), int(hip_center[1] * height))
        
        # Draw alignment line (green if good, red if poor)
        alignment_score = analysis['body_alignment']
        color = (0, 255, 0) if alignment_score > 70 else (0, 0, 255)
        cv2.line(frame, nose_px, hip_px, color, 3)
        
        # Draw stroke efficiency indicators
        left_shoulder = landmarks['left_shoulder']
        left_wrist = landmarks['left_wrist']
        right_shoulder = landmarks['right_shoulder']
        right_wrist = landmarks['right_wrist']
        
        # Convert to pixel coordinates
        l_shoulder_px = (int(left_shoulder[0] * width), int(left_shoulder[1] * height))
        l_wrist_px = (int(left_wrist[0] * width), int(left_wrist[1] * height))
        r_shoulder_px = (int(right_shoulder[0] * width), int(right_shoulder[1] * height))
        r_wrist_px = (int(right_wrist[0] * width), int(right_wrist[1] * height))
        
        # Draw arm extension lines
        stroke_score = analysis['stroke_efficiency']
        stroke_color = (0, 255, 0) if stroke_score > 70 else (0, 165, 255)
        cv2.line(frame, l_shoulder_px, l_wrist_px, stroke_color, 2)
        cv2.line(frame, r_shoulder_px, r_wrist_px, stroke_color, 2)
        
        # Add score overlay in top-left corner
        y_offset = 80
        cv2.rectangle(frame, (10, 60), (300, 180), (0, 0, 0), -1)  # Background
        cv2.rectangle(frame, (10, 60), (300, 180), (255, 255, 255), 2)  # Border
        
        cv2.putText(frame, "LIVE ANALYSIS", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        cv2.putText(frame, f"Alignment: {alignment_score:.1f}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y_offset += 20
        cv2.putText(frame, f"Stroke: {stroke_score:.1f}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, stroke_color, 1)
        y_offset += 20
        cv2.putText(frame, f"Kick: {analysis['kick_score']:.1f}", (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    
    def _extract_landmarks(self, pose_landmarks) -> Dict[str, Tuple[float, float]]:
        landmarks = {}
        key_points = {
            'nose': self.mp_pose.PoseLandmark.NOSE,
            'left_shoulder': self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            'right_shoulder': self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            'left_elbow': self.mp_pose.PoseLandmark.LEFT_ELBOW,
            'right_elbow': self.mp_pose.PoseLandmark.RIGHT_ELBOW,
            'left_wrist': self.mp_pose.PoseLandmark.LEFT_WRIST,
            'right_wrist': self.mp_pose.PoseLandmark.RIGHT_WRIST,
            'left_hip': self.mp_pose.PoseLandmark.LEFT_HIP,
            'right_hip': self.mp_pose.PoseLandmark.RIGHT_HIP,
            'left_knee': self.mp_pose.PoseLandmark.LEFT_KNEE,
            'right_knee': self.mp_pose.PoseLandmark.RIGHT_KNEE,
        }
        
        for name, landmark_id in key_points.items():
            landmark = pose_landmarks.landmark[landmark_id]
            landmarks[name] = (landmark.x, landmark.y)
        
        return landmarks
    
    def _analyze_frame(self, landmarks: Dict) -> Dict[str, float]:
        # Simplified analysis for single file
        body_alignment = self._check_alignment(landmarks)
        stroke_efficiency = self._check_stroke(landmarks)
        kick_score = self._check_kick(landmarks)
        
        return {
            'body_alignment': body_alignment,
            'stroke_efficiency': stroke_efficiency,
            'kick_score': kick_score
        }
    
    def _check_alignment(self, landmarks: Dict) -> float:
        # Simple body alignment check
        nose = np.array(landmarks['nose'])
        left_hip = np.array(landmarks['left_hip'])
        right_hip = np.array(landmarks['right_hip'])
        hip_center = (left_hip + right_hip) / 2
        
        alignment_diff = abs(nose[0] - hip_center[0])
        return max(0, 100 - alignment_diff * 200)
    
    def _check_stroke(self, landmarks: Dict) -> float:
        # Simple stroke efficiency check
        left_shoulder = np.array(landmarks['left_shoulder'])
        left_elbow = np.array(landmarks['left_elbow'])
        left_wrist = np.array(landmarks['left_wrist'])
        
        # Calculate arm extension
        arm_span = np.linalg.norm(left_wrist - left_shoulder)
        return min(100, arm_span * 150)
    
    def _check_kick(self, landmarks: Dict) -> float:
        # Simple kick analysis
        left_hip = np.array(landmarks['left_hip'])
        left_knee = np.array(landmarks['left_knee'])
        
        leg_angle = np.linalg.norm(left_knee - left_hip)
        return min(100, leg_angle * 200)
    
    def _aggregate_analysis(self, frames_data: List[Dict], fps: float, total_frames: int) -> Dict[str, Any]:
        if not frames_data:
            return {'error': 'No pose data detected'}
        
        # Calculate averages
        alignment_scores = [f['body_alignment'] for f in frames_data]
        stroke_scores = [f['stroke_efficiency'] for f in frames_data]
        kick_scores = [f['kick_score'] for f in frames_data]
        
        avg_alignment = np.mean(alignment_scores)
        avg_stroke = np.mean(stroke_scores)
        avg_kick = np.mean(kick_scores)
        overall_score = (avg_alignment + avg_stroke + avg_kick) / 3
        
        # Generate recommendations
        recommendations = []
        if avg_alignment < 70:
            recommendations.append("Focus on maintaining straight body alignment")
        if avg_stroke < 70:
            recommendations.append("Work on arm extension and stroke technique")
        if avg_kick < 70:
            recommendations.append("Improve kick consistency and leg position")
        if not recommendations:
            recommendations.append("Great technique! Keep up the excellent work")
        
        return {
            'overall_score': round(overall_score, 1),
            'body_alignment': {'score': round(avg_alignment, 1)},
            'stroke_efficiency': {'score': round(avg_stroke, 1)},
            'kick_technique': {'score': round(avg_kick, 1)},
            'recommendations': recommendations,
            'frames_analyzed': len(frames_data)
        }
    
    def get_analysis_status(self, analysis_id: str) -> Dict[str, Any]:
        cursor = self.conn.cursor()
        cursor.execute("SELECT status, results, annotated_video_path FROM analyses WHERE id = ?", (analysis_id,))
        result = cursor.fetchone()
        
        if not result:
            return {'error': 'Analysis not found'}
        
        status, results_json, annotated_path = result
        response = {'status': status}
        if results_json:
            response['results'] = json.loads(results_json)
        if annotated_path:
            response['annotated_video_path'] = annotated_path
        
        return response

# Initialize analyzer
analyzer = SwimAnalyzer()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# API Routes
@app.route('/api/upload', methods=['POST'])
def upload_video():
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        file = request.files['video']
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file'}), 400
        
        file_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        file_extension = filename.rsplit('.', 1)[1].lower()
        unique_filename = f"{file_id}.{file_extension}"
        file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        
        file.save(file_path)
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'file_path': file_path
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze', methods=['POST'])
def analyze_video():
    try:
        data = request.get_json()
        if not data or 'file_path' not in data:
            return jsonify({'error': 'File path required'}), 400
        
        file_path = data['file_path']
        if not os.path.exists(file_path):
            return jsonify({'error': 'Video file not found'}), 404
        
        # Run analysis in background
        def run_analysis():
            analyzer.analyze_video(file_path)
        
        analysis_id = analyzer.analyze_video(file_path)
        
        return jsonify({
            'success': True,
            'analysis_id': analysis_id,
            'status': 'processing'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/status/<analysis_id>')
def get_status(analysis_id):
    try:
        result = analyzer.get_analysis_status(analysis_id)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<analysis_id>')
def download_annotated_video(analysis_id):
    try:
        cursor = analyzer.conn.cursor()
        cursor.execute("SELECT annotated_video_path FROM analyses WHERE id = ?", (analysis_id,))
        result = cursor.fetchone()
        
        if not result or not result[0]:
            return jsonify({'error': 'Annotated video not found'}), 404
        
        annotated_path = result[0]
        if not os.path.exists(annotated_path):
            return jsonify({'error': 'Annotated video file not found'}), 404
        
        return send_file(annotated_path, as_attachment=True, 
                        download_name=f"swim_analysis_{analysis_id}.mp4")
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/')
def index():
    return app.send_static_file('swim_analysis.html')

# HTML Template embedded in Python file
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Swim Analysis</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }
        .container { 
            max-width: 800px; 
            margin: 0 auto; 
            padding: 2rem;
        }
        .header {
            text-align: center;
            margin-bottom: 3rem;
            color: white;
        }
        .header h1 {
            font-size: 3rem;
            margin-bottom: 1rem;
            font-weight: 700;
        }
        .header p {
            font-size: 1.2rem;
            opacity: 0.9;
        }
        .upload-section {
            background: white;
            border-radius: 20px;
            padding: 2rem;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            margin-bottom: 2rem;
        }
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 3rem;
            text-align: center;
            transition: all 0.3s ease;
            cursor: pointer;
        }
        .upload-area:hover {
            border-color: #764ba2;
            background: #f8f9ff;
        }
        .upload-area.dragover {
            border-color: #764ba2;
            background: #f0f4ff;
        }
        .upload-icon {
            font-size: 4rem;
            margin-bottom: 1rem;
            color: #667eea;
        }
        .upload-text {
            font-size: 1.2rem;
            margin-bottom: 1rem;
            color: #666;
        }
        .file-input {
            display: none;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 1rem 2rem;
            border-radius: 50px;
            font-size: 1.1rem;
            cursor: pointer;
            transition: transform 0.2s ease;
            font-weight: 600;
            margin: 0.5rem;
        }
        .btn:hover {
            transform: translateY(-2px);
        }
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        .progress {
            margin-top: 2rem;
            display: none;
        }
        .progress-bar {
            width: 100%;
            height: 8px;
            background: #e0e0e0;
            border-radius: 4px;
            overflow: hidden;
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea, #764ba2);
            width: 0%;
            transition: width 0.3s ease;
        }
        .results {
            background: white;
            border-radius: 20px;
            padding: 2rem;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            display: none;
        }
        .score-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.5rem;
            margin: 2rem 0;
        }
        .score-card {
            background: #f8f9ff;
            padding: 1.5rem;
            border-radius: 15px;
            text-align: center;
        }
        .score-value {
            font-size: 2.5rem;
            font-weight: 700;
            color: #667eea;
            margin-bottom: 0.5rem;
        }
        .score-label {
            color: #666;
            font-weight: 500;
        }
        .recommendations {
            background: #f0f8ff;
            padding: 1.5rem;
            border-radius: 15px;
            margin-top: 2rem;
        }
        .recommendations h3 {
            color: #667eea;
            margin-bottom: 1rem;
        }
        .recommendations ul {
            list-style: none;
        }
        .recommendations li {
            padding: 0.5rem 0;
            padding-left: 1.5rem;
            position: relative;
        }
        .recommendations li:before {
            content: "→";
            position: absolute;
            left: 0;
            color: #667eea;
            font-weight: bold;
        }
        .status {
            text-align: center;
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 10px;
        }
        .status.processing {
            background: #fff3cd;
            color: #856404;
        }
        .status.completed {
            background: #d4edda;
            color: #155724;
        }
        .status.error {
            background: #f8d7da;
            color: #721c24;
        }
        /* Added styles for download section */
        .download-section {
            background: #e8f5e8;
            padding: 1.5rem;
            border-radius: 15px;
            margin-top: 2rem;
            text-align: center;
        }
        .download-section h3 {
            color: #2d5a2d;
            margin-bottom: 1rem;
        }
        .btn-download {
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏊‍♂️ AI Swim Analysis</h1>
            <p>Upload your swim video for instant technique analysis with annotated feedback</p>
        </div>
        
        <div class="upload-section">
            <div class="upload-area" onclick="document.getElementById('videoFile').click()">
                <div class="upload-icon">📹</div>
                <div class="upload-text">Click to upload or drag and drop your swim video</div>
                <div style="color: #999; font-size: 0.9rem;">Supports MP4, MOV, AVI, MKV (max 100MB)</div>
            </div>
            <input type="file" id="videoFile" class="file-input" accept=".mp4,.mov,.avi,.mkv">
            
            <div class="progress" id="progress">
                <div style="margin-bottom: 1rem; text-align: center; color: #666;">Processing video...</div>
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
            </div>
            
            <div class="status" id="status" style="display: none;"></div>
        </div>
        
        <div class="results" id="results">
            <h2 style="text-align: center; margin-bottom: 2rem; color: #667eea;">Analysis Results</h2>
            
            <div class="score-grid" id="scoreGrid">
                <!-- Scores will be populated here -->
            </div>
            
            <div class="recommendations" id="recommendations">
                <h3>Personalized Recommendations</h3>
                <ul id="recommendationsList">
                    <!-- Recommendations will be populated here -->
                </ul>
            </div>
            
            <!-- Added download section for annotated video -->
            <div class="download-section" id="downloadSection" style="display: none;">
                <h3>📥 Download Your Annotated Video</h3>
                <p style="margin-bottom: 1rem; color: #666;">Get your swim video with AI analysis overlays, pose landmarks, and real-time feedback</p>
                <button class="btn btn-download" id="downloadBtn" onclick="downloadVideo()">
                    Download Annotated Video
                </button>
            </div>
        </div>
    </div>

    <script>
        const fileInput = document.getElementById('videoFile');
        const uploadArea = document.querySelector('.upload-area');
        const progress = document.getElementById('progress');
        const progressFill = document.getElementById('progressFill');
        const status = document.getElementById('status');
        const results = document.getElementById('results');
        const downloadSection = document.getElementById('downloadSection');
        let currentAnalysisId = null;
        
        
        // Drag and drop handlers
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFile(files[0]);
            }
        });
        
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFile(e.target.files[0]);
            }
        });
        
        async function handleFile(file) {
            // Validate file
            const allowedTypes = ['video/mp4', 'video/mov', 'video/avi', 'video/x-msvideo'];
            if (!allowedTypes.includes(file.type)) {
                showStatus('Please select a valid video file (MP4, MOV, AVI)', 'error');
                return;
            }
            
            if (file.size > 100 * 1024 * 1024) {
                showStatus('File size must be less than 100MB', 'error');
                return;
            }
            
            try {
                // Upload file
                showStatus('Uploading video...', 'processing');
                progress.style.display = 'block';
                
                const formData = new FormData();
                formData.append('video', file);
                
                const uploadResponse = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                
                const uploadResult = await uploadResponse.json();
                
                if (!uploadResult.success) {
                    throw new Error(uploadResult.error);
                }
                
                // Start analysis
                showStatus('Analyzing swim technique and creating annotated video...', 'processing');
                
                const analyzeResponse = await fetch('/api/analyze', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        file_path: uploadResult.file_path
                    })
                });
                
                const analyzeResult = await analyzeResponse.json();
                
                if (!analyzeResult.success) {
                    throw new Error(analyzeResult.error);
                }
                
                currentAnalysisId = analyzeResult.analysis_id;
                
                // Poll for results
                pollResults(analyzeResult.analysis_id);
                
            } catch (error) {
                showStatus(`Error: ${error.message}`, 'error');
                progress.style.display = 'none';
            }
        }
        
        async function pollResults(analysisId) {
            const maxAttempts = 60; // 5 minutes max
            let attempts = 0;
            
            const poll = async () => {
                try {
                    const response = await fetch(`/api/status/${analysisId}`);
                    const result = await response.json();
                    
                    if (result.status === 'completed' && result.results) {
                        showResults(result.results);
                        progress.style.display = 'none';
                        status.style.display = 'none';
                        if (result.annotated_video_path) {
                            downloadSection.style.display = 'block';
                        }
                    } else if (result.status === 'failed') {
                        throw new Error('Analysis failed');
                    } else if (attempts < maxAttempts) {
                        attempts++;
                        const progressPercent = Math.min((attempts / maxAttempts) * 100, 90);
                        progressFill.style.width = progressPercent + '%';
                        setTimeout(poll, 5000); // Poll every 5 seconds
                    } else {
                        throw new Error('Analysis timeout');
                    }
                } catch (error) {
                    showStatus(`Error: ${error.message}`, 'error');
                    progress.style.display = 'none';
                }
            };
            
            poll();
        }
        
        function showStatus(message, type) {
            status.textContent = message;
            status.className = `status ${type}`;
            status.style.display = 'block';
        }
        
        function showResults(analysisResults) {
            const scoreGrid = document.getElementById('scoreGrid');
            const recommendationsList = document.getElementById('recommendationsList');
            
            // Clear previous results
            scoreGrid.innerHTML = '';
            recommendationsList.innerHTML = '';
            
            // Add overall score
            scoreGrid.innerHTML += `
                <div class="score-card">
                    <div class="score-value">${analysisResults.overall_score}</div>
                    <div class="score-label">Overall Score</div>
                </div>
            `;
            
            // Add individual scores
            const scores = [
                { label: 'Body Alignment', value: analysisResults.body_alignment.score },
                { label: 'Stroke Efficiency', value: analysisResults.stroke_efficiency.score },
                { label: 'Kick Technique', value: analysisResults.kick_technique.score }
            ];
            
            scores.forEach(score => {
                scoreGrid.innerHTML += `
                    <div class="score-card">
                        <div class="score-value">${score.value}</div>
                        <div class="score-label">${score.label}</div>
                    </div>
                `;
            });
            
            // Add recommendations
            analysisResults.recommendations.forEach(rec => {
                recommendationsList.innerHTML += `<li>${rec}</li>`;
            });
            
            results.style.display = 'block';
            results.scrollIntoView({ behavior: 'smooth' });
        }
        
        function downloadVideo() {
            if (currentAnalysisId) {
                window.open(`/api/download/${currentAnalysisId}`, '_blank');
            }
        }
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("🏊‍♂️ AI Swim Analysis Server Starting...")
    print("📱 Open http://localhost:5000 in your browser")
    print("📹 Upload a swim video to get instant analysis!")
    print("🎥 Now creates annotated videos with visual feedback!")
    
    # Install required packages if not available
    try:
        import cv2, mediapipe, flask, numpy
    except ImportError:
        print("⚠️  Installing required packages...")
        os.system("pip install opencv-python mediapipe flask numpy")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
