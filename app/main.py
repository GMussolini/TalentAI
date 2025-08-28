from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.api.endpoints import router
import os

# Create FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="AI-powered Resume Analysis API"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(router, prefix="/api/v1", tags=["resume-analysis"])

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    # Create necessary directories
    os.makedirs("data/embeddings", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)
    
    print("Resume Analyzer API started successfully!")
    print(f"Development mode: {os.getenv('DEVELOPMENT_MODE', 'true')}")

@app.get("/")
async def root():
    return {
        "message": "Resume Analyzer API",
        "version": settings.api_version,
        "docs": "/docs"
    }