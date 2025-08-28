import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from typing import Dict, List, Any
import json
import re
from app.services.embedding_service import EmbeddingService

class AIAnalyzer:
    def __init__(self, model_name: str = "microsoft/Phi-3-mini-4k-instruct", load_llm: bool = True):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.pipe = None
        self.load_llm = load_llm
        
        # Always load embedding service
        self.embedding_service = EmbeddingService()
        
        # Load LLM only if needed
        if self.load_llm:
            self._load_model()
    
    def _load_model(self):
        """Lazy loading of the LLM model with better error handling"""
        if self.model is None:
            print(f"Loading LLM model: {self.model_name}")
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Using device: {device}")
            
            try:
                # Load tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                
                # Configure tokenizer padding
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                # Load model with appropriate configuration
                if device == "cuda":
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        torch_dtype=torch.float16,
                        device_map="auto",
                        trust_remote_code=True,
                        low_cpu_mem_usage=True
                    )
                else:
                    # For CPU, use pipeline for better memory efficiency
                    self.pipe = pipeline(
                        "text-generation",
                        model=self.model_name,
                        torch_dtype=torch.float32,
                        device=-1,
                        trust_remote_code=True,
                        max_length=2048
                    )
                
                print(f"Model loaded successfully on {device}")
                
            except Exception as e:
                print(f"Error loading model: {e}")
                raise
    
    def analyze_resume_match(self, resume_data: Dict, job_model: Dict) -> Dict[str, Any]:
        """Analyze resume match with job model using structured prompting"""
        
        # Generate embeddings for similarity baseline
        resume_embeddings = self.embedding_service.embed_resume(resume_data)
        job_embeddings = self.embedding_service.embed_job_criteria(job_model)
        
        # Calculate similarity scores
        similarity_scores = self._calculate_similarity_scores(resume_embeddings, job_embeddings)
        
        # Extract skills with better matching
        matched_skills = self._match_skills_improved(resume_data, job_model)
        missing_skills = self._find_missing_skills_improved(resume_data, job_model)
        
        # Use LLM for detailed analysis if loaded
        if self.load_llm:
            analysis_prompt = self._create_structured_prompt(resume_data, job_model, similarity_scores)
            llm_response = self._generate_llm_response(analysis_prompt)
            analysis_result = self._parse_llm_response_improved(llm_response, job_model)
        else:
            analysis_result = self._enhanced_simple_analysis(resume_data, job_model, similarity_scores)
        
        return {
            "similarity_scores": similarity_scores,
            "llm_analysis": analysis_result,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills
        }
    
    def _create_structured_prompt(self, resume_data: Dict, job_model: Dict, similarity_scores: Dict) -> str:
        """Create a structured prompt for better LLM analysis"""
        
        # Extract key resume information
        skills_text = ', '.join(resume_data.get('skills', [])[:20])
        experience_summary = self._summarize_experience(resume_data.get('experience', []))
        education_summary = self._summarize_education(resume_data.get('education', []))
        
        prompt = f"""You are an expert recruiter analyzing a resume against specific job requirements.

TASK: Analyze the candidate's fit for the position and provide scores.

RESUME SUMMARY:
- Skills: {skills_text}
- Experience: {experience_summary}
- Education: {education_summary}

JOB REQUIREMENTS:
Position: {job_model['name']}
"""
        
        # Add categories with criteria
        for category in job_model['categories']:
            prompt += f"\n\n{category['category_name']} (Weight: {category['weight']}%):"
            for item in category['items']:
                mandatory = " [MANDATORY]" if item['is_mandatory'] else ""
                prompt += f"\n  - {item['name']} ({item['skill_level']}){mandatory}"
        
        prompt += """

INSTRUCTIONS:
1. Analyze how well the candidate matches EACH category
2. Consider skill level requirements (beginner/intermediate/advanced/expert)
3. Pay special attention to MANDATORY items
4. Be objective and precise in scoring

RESPONSE FORMAT (JSON):
{
    "category_scores": {
        "category_name": score (0-100),
        ...
    },
    "overall_match": overall_percentage (0-100),
    "strengths": ["strength1", "strength2", ...],
    "gaps": ["gap1", "gap2", ...],
    "recommendation": score (1-10),
    "justification": "brief explanation of scores"
}

Provide ONLY the JSON response, no additional text."""
        
        return prompt
    
    def _generate_llm_response(self, prompt: str) -> str:
        """Generate response with better error handling and formatting"""
        if not self.load_llm:
            return "{}"
        
        self._load_model()
        
        try:
            if self.pipe:
                # Use pipeline
                outputs = self.pipe(
                    prompt,
                    max_new_tokens=512,
                    temperature=0.3,  # Lower temperature for more consistent output
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id if self.tokenizer else None
                )
                response = outputs[0]['generated_text']
                # Extract only the generated part
                if prompt in response:
                    response = response.split(prompt)[-1].strip()
            else:
                # Use model directly
                inputs = self.tokenizer(
                    prompt, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=2048,
                    padding=True
                )
                
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=512,
                        temperature=0.3,
                        do_sample=True,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.pad_token_id
                    )
                
                response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                if prompt in response:
                    response = response.split(prompt)[-1].strip()
            
            return response
            
        except Exception as e:
            print(f"Error generating LLM response: {e}")
            return "{}"
    
    def _parse_llm_response_improved(self, response: str, job_model: Dict) -> Dict:
        """Improved parsing with validation and fallbacks"""
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                
                # Validate and normalize the result
                validated_result = {
                    "category_scores": {},
                    "overall_match": 0,
                    "strengths": [],
                    "gaps": [],
                    "recommendation": 5,
                    "justification": ""
                }
                
                # Validate category scores
                if "category_scores" in result:
                    for category in job_model['categories']:
                        cat_name = category['category_name']
                        if cat_name in result["category_scores"]:
                            score = result["category_scores"][cat_name]
                            # Ensure score is between 0 and 100
                            validated_result["category_scores"][cat_name] = max(0, min(100, float(score)))
                        else:
                            # Use a default score if missing
                            validated_result["category_scores"][cat_name] = 50
                
                # Copy other fields with validation
                if "overall_match" in result:
                    validated_result["overall_match"] = max(0, min(100, float(result["overall_match"])))
                else:
                    # Calculate from category scores if missing
                    if validated_result["category_scores"]:
                        validated_result["overall_match"] = sum(validated_result["category_scores"].values()) / len(validated_result["category_scores"])
                
                if "strengths" in result and isinstance(result["strengths"], list):
                    validated_result["strengths"] = result["strengths"][:5]  # Limit to 5
                
                if "gaps" in result and isinstance(result["gaps"], list):
                    validated_result["gaps"] = result["gaps"][:5]  # Limit to 5
                
                if "recommendation" in result:
                    validated_result["recommendation"] = max(1, min(10, int(result["recommendation"])))
                
                if "justification" in result:
                    validated_result["justification"] = str(result["justification"])
                
                return validated_result
                
        except Exception as e:
            print(f"Error parsing LLM response: {e}")
        
        # Fallback to structured analysis
        return self._fallback_analysis(job_model)
    
    def _enhanced_simple_analysis(self, resume_data: Dict, job_model: Dict, similarity_scores: Dict) -> Dict:
        """Enhanced analysis without LLM"""
        category_scores = {}
        strengths = []
        gaps = []
        
        # Analyze each category
        for category in job_model['categories']:
            cat_name = category['category_name']
            
            # Base score from similarity
            base_score = similarity_scores.get(f'category_{cat_name}', 0.5) * 100
            
            # Adjust based on skill matches
            matched_in_category = 0
            total_in_category = len(category['items'])
            mandatory_matched = 0
            mandatory_total = 0
            
            for item in category['items']:
                if self._skill_matches(item['name'], resume_data.get('skills', [])):
                    matched_in_category += 1
                    if item['is_mandatory']:
                        mandatory_matched += 1
                
                if item['is_mandatory']:
                    mandatory_total += 1
            
            # Calculate category score
            match_ratio = matched_in_category / total_in_category if total_in_category > 0 else 0
            mandatory_ratio = mandatory_matched / mandatory_total if mandatory_total > 0 else 1
            
            # Weighted score
            category_score = (base_score * 0.4 + match_ratio * 100 * 0.4 + mandatory_ratio * 100 * 0.2)
            category_scores[cat_name] = min(100, category_score)
            
            # Identify strengths and gaps
            if category_score >= 70:
                strengths.append(f"Strong match in {cat_name}")
            elif category_score < 50:
                gaps.append(f"Needs improvement in {cat_name}")
        
        # Calculate overall score
        overall_score = sum(category_scores.values()) / len(category_scores) if category_scores else 0
        
        # Generate recommendation
        if overall_score >= 80:
            recommendation = 8
        elif overall_score >= 60:
            recommendation = 6
        elif overall_score >= 40:
            recommendation = 4
        else:
            recommendation = 2
        
        return {
            "category_scores": category_scores,
            "overall_match": overall_score,
            "strengths": strengths,
            "gaps": gaps,
            "recommendation": recommendation,
            "justification": f"Based on skill matching and category analysis, candidate shows {overall_score:.0f}% match"
        }
    
    def _match_skills_improved(self, resume_data: Dict, job_model: Dict) -> List[Dict]:
        """Improved skill matching with fuzzy matching"""
        matched_skills = []
        resume_skills = resume_data.get('skills', [])
        resume_text = resume_data.get('raw_text', '').lower()
        
        for category in job_model['categories']:
            for item in category['items']:
                skill_name = item['name']
                
                # Check multiple matching strategies
                if self._skill_matches_advanced(skill_name, resume_skills, resume_text):
                    matched_skills.append({
                        "skill": skill_name,
                        "category": category['category_name'],
                        "required_level": item['skill_level'],
                        "weight": item['weight'],
                        "is_mandatory": item['is_mandatory']
                    })
        
        return matched_skills
    
    def _find_missing_skills_improved(self, resume_data: Dict, job_model: Dict) -> List[str]:
        """Find missing skills with better matching"""
        missing_skills = []
        resume_skills = resume_data.get('skills', [])
        resume_text = resume_data.get('raw_text', '').lower()
        
        for category in job_model['categories']:
            for item in category['items']:
                if item['is_mandatory']:
                    skill_name = item['name']
                    if not self._skill_matches_advanced(skill_name, resume_skills, resume_text):
                        missing_skills.append(skill_name)
        
        return missing_skills
    
    def _skill_matches(self, skill_name: str, resume_skills: List[str]) -> bool:
        """Basic skill matching"""
        skill_lower = skill_name.lower()
        for resume_skill in resume_skills:
            if skill_lower in resume_skill.lower() or resume_skill.lower() in skill_lower:
                return True
        return False
    
    def _skill_matches_advanced(self, skill_name: str, resume_skills: List[str], resume_text: str) -> bool:
        """Advanced skill matching with multiple strategies"""
        skill_lower = skill_name.lower()
        
        # Direct match in skills list
        for resume_skill in resume_skills:
            if self._fuzzy_match(skill_lower, resume_skill.lower()):
                return True
        
        # Check in full resume text
        if self._skill_in_context(skill_lower, resume_text):
            return True
        
        return False
    
    def _fuzzy_match(self, skill1: str, skill2: str) -> bool:
        """Fuzzy matching for skills"""
        # Exact match
        if skill1 == skill2:
            return True
        
        # Partial match
        if skill1 in skill2 or skill2 in skill1:
            return True
        
        # Common variations
        variations = {
            'js': ['javascript', 'node.js', 'nodejs'],
            'python': ['py', 'python3', 'python2'],
            'ml': ['machine learning', 'machinelearning'],
            'ai': ['artificial intelligence', 'a.i.'],
            'sql': ['mysql', 'postgresql', 'postgres', 'oracle', 'mssql'],
            'nosql': ['mongodb', 'cassandra', 'redis', 'dynamodb'],
            'aws': ['amazon web services', 'ec2', 's3', 'lambda'],
            'gcp': ['google cloud', 'google cloud platform'],
            'azure': ['microsoft azure', 'ms azure']
        }
        
        # Check variations
        for key, values in variations.items():
            if (skill1 in values or any(v in skill1 for v in values)) and \
               (skill2 == key or key in skill2):
                return True
            if (skill2 in values or any(v in skill2 for v in values)) and \
               (skill1 == key or key in skill1):
                return True
        
        return False
    
    def _skill_in_context(self, skill: str, text: str) -> bool:
        """Check if skill appears in resume text with context"""
        # Simple word boundary check
        import re
        pattern = r'\b' + re.escape(skill) + r'\b'
        return bool(re.search(pattern, text, re.IGNORECASE))
    
    def _summarize_experience(self, experiences: List[Dict]) -> str:
        """Summarize experience for prompt"""
        if not experiences:
            return "No experience listed"
        
        summary_parts = []
        for exp in experiences[:3]:  # Limit to 3 most recent
            title = exp.get('title', 'Unknown position')
            company = exp.get('company', 'Unknown company')
            period = exp.get('period', '')
            summary_parts.append(f"{title} at {company} ({period})")
        
        return "; ".join(summary_parts)
    
    def _summarize_education(self, education: List[Dict]) -> str:
        """Summarize education for prompt"""
        if not education:
            return "No education listed"
        
        summary_parts = []
        for edu in education[:2]:  # Limit to 2 most recent
            text = edu.get('text', '').strip()
            if text:
                # Extract key parts
                lines = text.split('\n')
                if lines:
                    summary_parts.append(lines[0])
        
        return "; ".join(summary_parts) if summary_parts else "Education information available"
    
    def _fallback_analysis(self, job_model: Dict) -> Dict:
        """Fallback analysis when LLM parsing fails"""
        category_scores = {}
        for category in job_model['categories']:
            category_scores[category['category_name']] = 50  # Default middle score
        
        return {
            "category_scores": category_scores,
            "overall_match": 50,
            "strengths": ["Unable to perform detailed analysis"],
            "gaps": ["Manual review recommended"],
            "recommendation": 5,
            "justification": "Automated analysis incomplete - manual review needed"
        }
    
    def _calculate_similarity_scores(self, resume_embeddings: Dict, job_embeddings: Dict) -> Dict[str, float]:
        """Calculate similarity scores between resume and job embeddings"""
        scores = {}
        
        # Overall similarity
        if 'full_text' in resume_embeddings and 'description' in job_embeddings:
            scores['overall'] = self.embedding_service.calculate_similarity(
                resume_embeddings['full_text'],
                job_embeddings['description']
            )
        
        # Category-wise similarity
        for key, job_embedding in job_embeddings.items():
            if key.startswith('category_'):
                category_name = key.replace('category_', '')
                max_similarity = 0
                
                # Find best matching resume section
                for resume_key, resume_embedding in resume_embeddings.items():
                    similarity = self.embedding_service.calculate_similarity(
                        resume_embedding, job_embedding
                    )
                    max_similarity = max(max_similarity, similarity)
                
                scores[f'category_{category_name}'] = max_similarity
        
        return scores