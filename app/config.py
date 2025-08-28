import os
from pathlib import Path
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # API Settings
    api_title: str = "Resume Analyzer API"
    api_version: str = "1.0.0"
    
    # Model Settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "microsoft/Phi-3-mini-4k-instruct"
    
    # Paths
    base_dir: Path = Path(__file__).parent.parent
    data_dir: Path = base_dir / "data"
    embeddings_dir: Path = data_dir / "embeddings"
    models_dir: Path = data_dir / "models"
    
    # Weights for scoring
    skill_match_weight: float = 0.4
    experience_weight: float = 0.3
    context_weight: float = 0.3
    
    class Config:
        env_file = ".env"
        extra = "ignore"  # Ignora campos extras no .env

settings = Settings()