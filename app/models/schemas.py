from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Optional, Any
from enum import Enum

class SkillLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"

class CriteriaItem(BaseModel):
    name: str
    skill_level: SkillLevel
    weight: int = Field(ge=0, le=100)
    is_mandatory: bool = False

class CategoryCriteria(BaseModel):
    category_name: str
    weight: int = Field(ge=0, le=100)
    items: List[CriteriaItem]

class JobModel(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    id: str
    name: str
    description: Optional[str] = None
    categories: List[CategoryCriteria]
    total_categories: int
    total_criteria: int
    mandatory_criteria: int

class ResumeAnalysisRequest(BaseModel):
    job_models: List[JobModel]

class AnalysisResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    model_id: str
    model_name: str
    overall_score: float = Field(ge=0, le=100)
    category_scores: Dict[str, float]
    matched_skills: List[Dict[str, Any]]  # Corrigido: any -> Any
    missing_skills: List[str]
    recommendations: List[str]
    confidence_level: float

class ResumeAnalysisResponse(BaseModel):
    resume_id: str
    candidate_name: Optional[str]
    results: List[AnalysisResult]
    processing_time: float