import os
import sys
from pathlib import Path

# Repo root contains `cv_processing/`; backend is run as a flat script package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_root = str(_REPO_ROOT)
if _root not in sys.path:
    sys.path.insert(0, _root)

from celery import Celery
from database import SessionLocal
from models import Analysis, Event, Round, StrategicConclusion, JobStatus
from cv_processing.hybrid_detector import HybridGameEventExtractor
from cv_processing.analytics import (
    analyze_positions,
    generate_conclusions,
    segment_events_into_rounds,
    summarize_rounds,
)
import yt_dlp
import time
import re

# Configure Celery
redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
celery_app = Celery("vodnet_worker", broker=redis_url, backend=redis_url)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def _download_video(url: str, output_dir: str) -> str:
    """Download video using yt-dlp"""
    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'quiet': False,
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        # Ensure .mp4 extension if merged
        if not filename.endswith('.mp4'):
            base = os.path.splitext(filename)[0]
            if os.path.exists(base + '.mp4'):
                return base + '.mp4'
        return filename

@celery_app.task(bind=True)
def analyze_video_task(self, job_id: str, video_url: str, map_name: str):
    """Background task to analyze video"""
    db = SessionLocal()
    try:
        # Update job status
        job = db.query(JobStatus).filter(JobStatus.job_id == job_id).first()
        if not job:
            return {"status": "failed", "error": "Job not found"}
            
        job.status = "processing"
        db.commit()
        
        # Create temporary directory for download
        video_dir = os.path.join("data", "temp_downloads", job_id)
        os.makedirs(video_dir, exist_ok=True)
        
        # 1. Download Video
        try:
            video_path = _download_video(video_url, video_dir)
        except Exception as e:
            job.status = "failed"
            job.error = f"Download failed: {str(e)}"
            db.commit()
            return
            
        # 2. Run Extraction
        # Use default model paths - in container, these should be volume mounted
        extractor = HybridGameEventExtractor(
            video_path=video_path,
            yolo_model_path="data/model/oldmodel.pt",
            templates_dir="templates", # Mounted volume
            detection_mode="hybrid",
            map_name=map_name
        )
        
        events = extractor.extract_events()
        job.progress = 60
        db.commit()
        
        # 3. Run Analytics
        rounds_data = extractor.rounds_data or segment_events_into_rounds(events)
        round_summaries = summarize_rounds(events, rounds_data=rounds_data)
        summary_by_round = {}
        for summary in round_summaries:
            match = re.match(r"^\s*Round\s+(\d+)\s*:", str(summary))
            if match:
                summary_by_round[int(match.group(1))] = summary
        patterns = analyze_positions(events, rounds_data=rounds_data)
        conclusions = generate_conclusions(patterns)
        job.progress = 80
        db.commit()
        
        # 4. Save Results to DB
        # Create Analysis record
        analysis = Analysis(
            ext_id=job_id, # Use job_id as external ID
            map=map_name,
            created_ms=int(time.time() * 1000)
        )
        db.add(analysis)
        db.flush() # Get ID
        
        # Save Events
        event_objects = []
        for e in events:
            event_objects.append(Event(
                analysis_id=analysis.id,
                timestamp_ms=e["timestamp_ms"],
                event_type=e["event_type"],
                confidence=e.get("confidence"),
                detection_method=e.get("detection_method"),
                details=e.get("details")
            ))
        db.bulk_save_objects(event_objects)
        
        # Save Rounds
        round_objects = []
        for r in rounds_data:
            start_ts = int(r["start_ts"])
            end_ts = int(r["end_ts"])
            round_events = r.get("events")
            if not isinstance(round_events, list) or not round_events:
                round_events = [
                    ev for ev in events
                    if start_ts <= int(ev.get("timestamp_ms", 0)) <= end_ts
                ]
            details = r.get("details") if isinstance(r.get("details"), dict) else {}
            details = dict(details)
            details["events_count"] = len(round_events)
            summary_text = summary_by_round.get(int(r["round"]))
            if summary_text:
                details["summary"] = summary_text
            round_objects.append(Round(
                analysis_id=analysis.id,
                number=r["round"],
                start_ts=start_ts,
                end_ts=end_ts,
                details=details
            ))
        db.bulk_save_objects(round_objects)
        
        # Save Conclusions
        conclusion_objects = []
        for c in conclusions:
            # Parse the text conclusion back into structured data if possible, 
            # or just save text. For now, we save text in details.
            conclusion_objects.append(StrategicConclusion(
                analysis_id=analysis.id,
                text=c,
                details={} 
            ))
        db.bulk_save_objects(conclusion_objects)
        
        # Update Job Status
        job.status = "completed"
        job.progress = 100
        job.result_id = analysis.id
        db.commit()
        
        # Cleanup video file (optional - maybe keep for debugging)
        # os.remove(video_path)
        
    except Exception as e:
        job.status = "failed"
        job.error = str(e)
        db.commit()
        raise
    finally:
        db.close()


