import PyPDF2
import docx
import re
from typing import Dict, List, Any, Optional
import spacy
from datetime import datetime
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
import os

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except:
    pass

class DocumentParser:
    def __init__(self):
        # Try to load spaCy model, fallback to basic if not available
        try:
            self.nlp = spacy.load("pt_core_news_sm")
        except:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except:
                print("SpaCy model not found. Install with: python -m spacy download pt_core_news_sm")
                self.nlp = None
        
        # Common section headers in multiple languages
        self.section_headers = {
            'experience': [
                'experiência', 'experience', 'experiencia profissional', 
                'professional experience', 'work experience', 'histórico profissional',
                'experiências', 'emprego', 'trabalho', 'career'
            ],
            'education': [
                'educação', 'education', 'formação', 'formação acadêmica',
                'academic background', 'estudos', 'escolaridade', 'qualificações'
            ],
            'skills': [
                'habilidades', 'skills', 'competências', 'conhecimentos',
                'technical skills', 'soft skills', 'ferramentas', 'tecnologias',
                'competencias', 'qualificações técnicas'
            ],
            'languages': [
                'idiomas', 'languages', 'línguas', 'fluência', 'language skills'
            ],
            'certifications': [
                'certificações', 'certifications', 'certificados', 'cursos',
                'qualificações', 'credenciais', 'licenses', 'training'
            ],
            'projects': [
                'projetos', 'projects', 'trabalhos', 'portfolio', 'realizações'
            ],
            'summary': [
                'resumo', 'summary', 'objetivo', 'objective', 'perfil', 'profile',
                'about', 'sobre', 'apresentação'
            ]
        }
        
        # Skill patterns
        self.skill_patterns = [
            r'(?:conhecimento|experiência|domínio|fluente|proficiente) (?:em|de|com) ([\w\s\+\#\.]+)',
            r'(?:knowledge|experience|proficient|fluent) (?:in|with|of) ([\w\s\+\#\.]+)',
            r'([\w\+\#\.]+)(?:\s*[\-–]\s*(?:Avançado|Intermediário|Básico|Advanced|Intermediate|Basic))',
            r'(?:Tecnologias|Technologies|Ferramentas|Tools):\s*([\w\s\,\.\+\#\-]+)',
        ]
        
        # Contact patterns
        self.contact_patterns = {
            'email': r'[\w\.-]+@[\w\.-]+\.\w+',
            'phone': r'(?:\+\d{1,3}\s?)?(?:\(\d{1,4}\)\s?)?\d{1,4}[\s\-]?\d{1,4}[\s\-]?\d{1,5}',
            'linkedin': r'linkedin\.com/in/[\w\-]+',
            'github': r'github\.com/[\w\-]+'
        }
    
    def parse_document(self, file_path: str) -> Dict[str, Any]:
        """Parse document and extract structured information"""
        # Extract raw text based on file type
        if file_path.lower().endswith('.pdf'):
            raw_text = self._extract_text_from_pdf(file_path)
        elif file_path.lower().endswith('.docx'):
            raw_text = self._extract_text_from_docx(file_path)
        else:
            raise ValueError("Unsupported file format. Only PDF and DOCX are supported.")
        
        # Process the text
        parsed_data = {
            'raw_text': raw_text,
            'candidate_info': self._extract_candidate_info(raw_text),
            'sections': self._extract_sections(raw_text),
            'skills': self._extract_skills(raw_text),
            'experience': self._extract_experience(raw_text),
            'education': self._extract_education(raw_text),
            'languages': self._extract_languages(raw_text),
            'certifications': self._extract_certifications(raw_text)
        }
        
        return parsed_data
    
    def _extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Error reading PDF: {e}")
            raise
        
        return text.strip()
    
    def _extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        text = ""
        try:
            doc = docx.Document(file_path)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
        except Exception as e:
            print(f"Error reading DOCX: {e}")
            raise
        
        return text.strip()
    
    def _extract_candidate_info(self, text: str) -> Dict[str, Optional[str]]:
        """Extract candidate contact information"""
        info = {
            'name': None,
            'email': None,
            'phone': None,
            'linkedin': None,
            'github': None,
            'location': None
        }
        
        # Extract name (usually in the first few lines)
        lines = text.split('\n')
        for i, line in enumerate(lines[:10]):  # Check first 10 lines
            line = line.strip()
            if line and len(line.split()) <= 4 and not any(char.isdigit() for char in line):
                # Skip common headers
                if not any(header in line.lower() for header in ['curriculum', 'resume', 'cv']):
                    info['name'] = line
                    break
        
        # Extract contact information
        for key, pattern in self.contact_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                info[key] = match.group(0)
        
        # Extract location (simple heuristic)
        location_pattern = r'(?:Location|Localização|Cidade|City):\s*([^\n]+)'
        location_match = re.search(location_pattern, text, re.IGNORECASE)
        if location_match:
            info['location'] = location_match.group(1).strip()
        
        return info
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """Extract text sections based on headers"""
        sections = {}
        lines = text.split('\n')
        
        current_section = None
        current_content = []
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Check if line is a section header
            is_header = False
            for section_type, headers in self.section_headers.items():
                if any(header in line_lower for header in headers):
                    # Save previous section
                    if current_section:
                        sections[current_section] = '\n'.join(current_content).strip()
                    
                    current_section = section_type
                    current_content = []
                    is_header = True
                    break
            
            # Add content to current section
            if not is_header and current_section:
                current_content.append(line)
        
        # Save last section
        if current_section:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def _extract_skills(self, text: str) -> List[str]:
        """Extract skills using multiple strategies"""
        skills = set()
        
        # Strategy 1: Extract from skills section
        sections = self._extract_sections(text)
        if 'skills' in sections:
            skills_text = sections['skills']
            
            # Split by common delimiters
            for delimiter in [',', ';', '•', '·', '\n', '|']:
                parts = skills_text.split(delimiter)
                for part in parts:
                    skill = part.strip()
                    if 2 < len(skill) < 50:  # Reasonable skill length
                        skills.add(skill)
        
        # Strategy 2: Use patterns
        for pattern in self.skill_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                if isinstance(match, tuple):
                    match = match[0]
                # Split multiple skills
                for skill in re.split(r'[,;]', match):
                    skill = skill.strip()
                    if 2 < len(skill) < 50:
                        skills.add(skill)
        
        # Strategy 3: Look for technology keywords
        tech_keywords = [
            'Python', 'Java', 'JavaScript', 'C++', 'C#', 'Ruby', 'PHP', 'Swift',
            'React', 'Angular', 'Vue', 'Node.js', 'Django', 'Flask', 'Spring',
            'Docker', 'Kubernetes', 'AWS', 'Azure', 'GCP', 'Linux', 'Git',
            'SQL', 'NoSQL', 'MongoDB', 'PostgreSQL', 'MySQL', 'Redis',
            'Machine Learning', 'Deep Learning', 'TensorFlow', 'PyTorch',
            'Agile', 'Scrum', 'DevOps', 'CI/CD', 'REST', 'GraphQL',
            'HTML', 'CSS', 'TypeScript', 'Golang', 'Rust', 'Scala'
        ]
        
        text_lower = text.lower()
        for tech in tech_keywords:
            if tech.lower() in text_lower:
                skills.add(tech)
        
        # Clean and filter skills
        cleaned_skills = []
        for skill in skills:
            # Remove common words and clean
            skill = re.sub(r'^(and|or|de|com|em|in|with|of)\s+', '', skill, flags=re.IGNORECASE)
            skill = skill.strip('.,;:()[]{}')
            
            if skill and len(skill) > 2:
                cleaned_skills.append(skill)
        
        return sorted(list(set(cleaned_skills)))
    
    def _extract_experience(self, text: str) -> List[Dict[str, Any]]:
        """Extract work experience"""
        experiences = []
        
        # Get experience section
        sections = self._extract_sections(text)
        exp_text = sections.get('experience', text)  # Fallback to full text
        
        # Common patterns for job entries
        job_patterns = [
            # Pattern: Title at Company (Period)
            r'([^\n]+?)\s+(?:at|em|@)\s+([^\n]+?)\s*[\(\[]?(\d{4}[\s\-–]+(?:\d{4}|(?:Presente|Present|Atual|Current)))[\)\]]?',
            # Pattern: Company | Title | Period
            r'([^\|]+)\s*\|\s*([^\|]+)\s*\|\s*(\d{4}[\s\-–]+(?:\d{4}|(?:Presente|Present|Atual|Current)))',
            # Pattern: Period: Title at Company
            r'(\d{4}[\s\-–]+(?:\d{4}|(?:Presente|Present|Atual|Current))):\s*([^\n]+?)\s+(?:at|em)\s+([^\n]+)',
        ]
        
        for pattern in job_patterns:
            matches = re.findall(pattern, exp_text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                if len(match) >= 3:
                    # Determine order based on pattern
                    if 'at' in pattern or 'em' in pattern:
                        title, company, period = match[0], match[1], match[2]
                    else:
                        company, title, period = match[0], match[1], match[2]
                    
                    experiences.append({
                        'title': title.strip(),
                        'company': company.strip(),
                        'period': period.strip(),
                        'raw_text': f"{title} at {company} ({period})"
                    })
        
        # Remove duplicates
        seen = set()
        unique_experiences = []
        for exp in experiences:
            key = (exp['title'], exp['company'])
            if key not in seen:
                seen.add(key)
                unique_experiences.append(exp)
        
        return unique_experiences
    
    def _extract_education(self, text: str) -> List[Dict[str, str]]:
        """Extract education information"""
        education = []
        
        # Get education section
        sections = self._extract_sections(text)
        edu_text = sections.get('education', text)  # Fallback to full text
        
        # Common education patterns
        edu_patterns = [
            # Degree in Field - Institution (Year)
            r'([^\n]+?)\s+(?:em|in)\s+([^\n]+?)\s*[-–]\s*([^\n]+?)\s*[\(\[]?(\d{4}(?:\s*[-–]\s*\d{4})?)[\)\]]?',
            # Institution | Degree | Year
            r'([^\|]+)\s*\|\s*([^\|]+)\s*\|\s*(\d{4}(?:\s*[-–]\s*\d{4})?)',
            # Simple pattern: Line with year
            r'([^\n]+?\d{4}(?:\s*[-–]\s*\d{4})?[^\n]*)',
        ]
        
        for pattern in edu_patterns:
            matches = re.findall(pattern, edu_text, re.IGNORECASE | re.MULTILINE)
            for match in matches:
                if isinstance(match, tuple) and len(match) >= 1:
                    text_match = ' '.join(match).strip()
                else:
                    text_match = str(match).strip()
                
                if text_match and len(text_match) > 10:
                    education.append({
                        'text': text_match,
                        'raw_text': text_match
                    })
        
        # Remove duplicates
        seen = set()
        unique_education = []
        for edu in education:
            if edu['text'] not in seen:
                seen.add(edu['text'])
                unique_education.append(edu)
        
        return unique_education[:5]  # Limit to 5 entries
    
    def _extract_languages(self, text: str) -> List[Dict[str, str]]:
        """Extract language skills"""
        languages = []
        
        # Common language patterns
        language_patterns = [
            r'(Português|Portuguese|Inglês|English|Espanhol|Spanish|Francês|French|Alemão|German|Italiano|Italian|Mandarim|Mandarin|Chinese)\s*[-–:]?\s*(Nativo|Native|Fluente|Fluent|Avançado|Advanced|Intermediário|Intermediate|Básico|Basic)?',
        ]
        
        for pattern in language_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                language, level = match[0], match[1] if len(match) > 1 else 'Not specified'
                languages.append({
                    'language': language,
                    'level': level or 'Not specified'
                })
        
        # Remove duplicates
        seen = set()
        unique_languages = []
        for lang in languages:
            key = lang['language'].lower()
            if key not in seen:
                seen.add(key)
                unique_languages.append(lang)
        
        return unique_languages
    
    def _extract_certifications(self, text: str) -> List[str]:
        """Extract certifications"""
        certifications = []
        
        # Get certifications section
        sections = self._extract_sections(text)
        cert_text = sections.get('certifications', text)
        
        # Common certification patterns
        cert_patterns = [
            r'(?:Certificado|Certificate|Certification|Certified)\s+(?:em|in|de)?\s*([^\n\(\)]+?)(?:\s*[\(\[]?\d{4}[\)\]]?)?',
            r'([A-Z][A-Z\s\+\-]+)(?:\s*Certified|\s*Certification)',  # AWS Certified, etc.
        ]
        
        for pattern in cert_patterns:
            matches = re.findall(pattern, cert_text, re.IGNORECASE)
            for match in matches:
                cert = match.strip()
                if cert and len(cert) > 5 and len(cert) < 100:
                    certifications.append(cert)
        
        # Clean and deduplicate
        cleaned_certs = []
        seen = set()
        for cert in certifications:
            cert_clean = cert.strip('.,;:')
            if cert_clean.lower() not in seen:
                seen.add(cert_clean.lower())
                cleaned_certs.append(cert_clean)
        
        return cleaned_certs[:10]  # Limit to 10 certifications