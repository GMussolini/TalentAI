from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Any
import torch
import os

class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        
        # Create data directory if it doesn't exist
        persist_directory = "./data/embeddings"
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB with new API
        self.chroma_client = chromadb.PersistentClient(
            path=persist_directory
        )
        
        # Create or get collection
        try:
            self.collection = self.chroma_client.get_collection(name="resume_embeddings")
        except:
            self.collection = self.chroma_client.create_collection(
                name="resume_embeddings",
                metadata={"hnsw:space": "cosine"}  # Use cosine similarity
            )
    
    def embed_text(self, text: str) -> np.ndarray:
        """Generate embeddings for text"""
        return self.model.encode(text)
    
    def embed_resume(self, resume_data: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Generate embeddings for different resume sections"""
        embeddings = {}
        
        # Embed full text
        embeddings['full_text'] = self.embed_text(resume_data['raw_text'])
        
        # Embed sections
        for section_name, section_text in resume_data['sections'].items():
            if section_text:  # Only embed non-empty sections
                embeddings[f'section_{section_name}'] = self.embed_text(section_text)
        
        # Embed skills as a single text
        if resume_data['skills']:
            skills_text = ' '.join(resume_data['skills'])
            embeddings['skills'] = self.embed_text(skills_text)
        
        return embeddings
    
    def embed_job_criteria(self, job_model: Dict) -> Dict[str, np.ndarray]:
        """Generate embeddings for job criteria"""
        embeddings = {}
        
        # Embed job description
        if job_model.get('description'):
            embeddings['description'] = self.embed_text(job_model['description'])
        else:
            # If no description, create one from the job name
            embeddings['description'] = self.embed_text(job_model['name'])
        
        # Embed each category and its criteria
        for category in job_model['categories']:
            category_text = f"{category['category_name']}: "
            criteria_texts = []
            
            for item in category['items']:
                criteria_texts.append(f"{item['name']} ({item['skill_level']})")
            
            category_text += ' '.join(criteria_texts)
            embeddings[f"category_{category['category_name']}"] = self.embed_text(category_text)
        
        return embeddings
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        # Ensure embeddings are numpy arrays
        if not isinstance(embedding1, np.ndarray):
            embedding1 = np.array(embedding1)
        if not isinstance(embedding2, np.ndarray):
            embedding2 = np.array(embedding2)
            
        # Calculate cosine similarity
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return float(dot_product / (norm1 * norm2))
    
    def store_embeddings(self, id: str, embeddings: Dict[str, np.ndarray], metadata: Dict = None):
        """Store embeddings in ChromaDB"""
        for key, embedding in embeddings.items():
            # Prepare metadata
            doc_metadata = {
                "id": id,
                "type": key,
                **(metadata or {})
            }
            
            # Store in ChromaDB
            self.collection.add(
                embeddings=[embedding.tolist()],
                documents=[f"{id}_{key}"],  # Add a document as ChromaDB requires it
                ids=[f"{id}_{key}"],
                metadatas=[doc_metadata]
            )
    
    def search_similar(self, query_embedding: np.ndarray, n_results: int = 5) -> Dict[str, Any]:
        """Search for similar embeddings"""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and results['ids'][0]:
            for i in range(len(results['ids'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'distance': results['distances'][0][i] if results['distances'] else None,
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'document': results['documents'][0][i] if results['documents'] else None
                })
        
        return formatted_results
    
    def delete_embeddings(self, id_prefix: str):
        """Delete embeddings by ID prefix"""
        # Get all IDs that start with the prefix
        all_results = self.collection.get()
        ids_to_delete = [
            id for id in all_results['ids'] 
            if id.startswith(id_prefix)
        ]
        
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)