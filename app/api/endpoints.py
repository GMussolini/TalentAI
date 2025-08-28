from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Form, Body
from fastapi.responses import JSONResponse
from typing import List, Optional, Union
import tempfile
import os
import time
import uuid
import json
from pydantic import ValidationError
from app.models.schemas import (
    ResumeAnalysisRequest, 
    ResumeAnalysisResponse,
    AnalysisResult
)
from app.services.document_parser import DocumentParser
from app.services.ai_analyzer import AIAnalyzer
from app.services.scoring_service import ScoringService

router = APIRouter()

# Check if we're in development mode
DEVELOPMENT_MODE = os.getenv("DEVELOPMENT_MODE", "true").lower() == "true"

# Initialize services
document_parser = DocumentParser()
ai_analyzer = AIAnalyzer(load_llm=not DEVELOPMENT_MODE)
scoring_service = ScoringService()

if DEVELOPMENT_MODE:
    print("Running in DEVELOPMENT MODE - LLM loading disabled for faster startup")

@router.post("/analyze-resume", response_model=ResumeAnalysisResponse)
async def analyze_resume(
    resume: UploadFile = File(...),
    request: Union[str, ResumeAnalysisRequest] = Form(...)
):
    """
    Analyze a resume against multiple job models
    
    The request parameter can be either:
    - A JSON string (when using multipart/form-data)
    - A ResumeAnalysisRequest object (when using application/json)
    """
    start_time = time.time()
    
    # Validate file type
    if not resume.filename.endswith(('.pdf', '.docx')):
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported")
    
    # Handle request parameter - can be string or object
    if isinstance(request, str):
        try:
            # Parse JSON string
            request_data = json.loads(request)
            validated_request = ResumeAnalysisRequest(**request_data)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {str(e)}")
        except ValidationError as e:
            raise HTTPException(status_code=400, detail=f"Validation error: {e.errors()}")
    elif isinstance(request, ResumeAnalysisRequest):
        validated_request = request
    else:
        raise HTTPException(status_code=400, detail="Invalid request format")
    
    # Validate request has job models
    if not validated_request.job_models:
        raise HTTPException(status_code=400, detail="At least one job model is required")
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(resume.filename)[1]) as tmp_file:
        content = await resume.read()
        tmp_file.write(content)
        tmp_file_path = tmp_file.name
    
    try:
        # Parse resume
        print(f"Parsing resume: {resume.filename}")
        resume_data = document_parser.parse_document(tmp_file_path)
        
        # Extract candidate name
        candidate_name = _extract_candidate_name(resume_data)
        print(f"Candidate: {candidate_name}")
        
        # Analyze against each job model
        results = []
        for job_model in validated_request.job_models:
            print(f"Analyzing against model: {job_model.name}")
            
            # Run AI analysis
            analysis = ai_analyzer.analyze_resume_match(
                resume_data, 
                job_model.dict()
            )
            
            # Calculate final scores
            final_scores = scoring_service.calculate_final_score(analysis)
            
            # Create result
            result = AnalysisResult(
                model_id=job_model.id,
                model_name=job_model.name,
                overall_score=final_scores['overall_score'],
                category_scores=final_scores['category_scores'],
                matched_skills=final_scores['matched_skills'],
                missing_skills=final_scores['missing_skills'],
                recommendations=final_scores['recommendations'],
                confidence_level=final_scores['confidence_level']
            )
            results.append(result)
        
        # Create response
        response = ResumeAnalysisResponse(
            resume_id=str(uuid.uuid4()),
            candidate_name=candidate_name,
            results=results,
            processing_time=time.time() - start_time
        )
        
        print(f"Analysis completed in {response.processing_time:.2f}s")
        return response
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing resume: {str(e)}")
        
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)

@router.post("/analyze-batch")
async def analyze_batch(
    resumes: List[UploadFile] = File(...),
    request: Union[str, ResumeAnalysisRequest] = Form(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    Analyze multiple resumes in batch
    """
    # Handle request parameter - can be string or object
    if isinstance(request, str):
        try:
            request_data = json.loads(request)
            validated_request = ResumeAnalysisRequest(**request_data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid request: {str(e)}")
    else:
        validated_request = request
    
    batch_id = str(uuid.uuid4())
    
    # Start background processing
    background_tasks.add_task(
        _process_batch,
        batch_id,
        resumes,
        validated_request
    )
    
    return {
        "batch_id": batch_id,
        "status": "processing",
        "resume_count": len(resumes),
        "message": "Batch processing started. Use /batch-status/{batch_id} to check progress."
    }

@router.get("/batch-status/{batch_id}")
async def get_batch_status(batch_id: str):
    """
    Get status of batch processing
    """
    # This would check a database or cache for actual implementation
    return {
        "batch_id": batch_id,
        "status": "processing",
        "processed": 0,
        "total": 0,
        "results": []
    }

def _extract_candidate_name(resume_data: dict) -> str:
    """Extract candidate name from parsed resume data"""
    # First try the candidate_info field
    if resume_data.get('candidate_info') and resume_data['candidate_info'].get('name'):
        return resume_data['candidate_info']['name']
    
    # Fallback to old method
    text = resume_data.get('raw_text', '')
    lines = text.split('\n')
    
    for line in lines[:5]:
        line = line.strip()
        if line and len(line.split()) <= 4:
            if not any(header in line.lower() for header in ['currículo', 'cv', 'curriculum']):
                return line
    
    return "Nome não identificado"

async def _process_batch(batch_id: str, resumes: List[UploadFile], request: ResumeAnalysisRequest):
    """Process batch of resumes in background"""
    # Implementation for batch processing
    # This would save results to database/cache
    pass

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "services": {
            "document_parser": "active",
            "ai_analyzer": "active",
            "scoring_service": "active"
        },
        "development_mode": DEVELOPMENT_MODE
    }