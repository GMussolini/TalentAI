from typing import Dict, List, Any, Tuple
from app.config import settings
import numpy as np

class ScoringService:
    def __init__(self):
        self.skill_match_weight = settings.skill_match_weight
        self.experience_weight = settings.experience_weight
        self.context_weight = settings.context_weight
        
        # Additional scoring parameters
        self.mandatory_penalty = 0.3  # 30% penalty for missing mandatory skills
        self.level_mismatch_penalty = {
            'beginner': {'intermediate': 0.2, 'advanced': 0.4, 'expert': 0.6},
            'intermediate': {'beginner': -0.1, 'advanced': 0.2, 'expert': 0.4},
            'advanced': {'beginner': -0.2, 'intermediate': -0.1, 'expert': 0.2},
            'expert': {'beginner': -0.3, 'intermediate': -0.2, 'advanced': -0.1}
        }
    
    def calculate_final_score(self, analysis_result: Dict) -> Dict[str, Any]:
        """Calculate comprehensive final scores with detailed analysis"""
        
        # Extract all components
        similarity_scores = analysis_result.get('similarity_scores', {})
        llm_analysis = analysis_result.get('llm_analysis', {})
        matched_skills = analysis_result.get('matched_skills', [])
        missing_skills = analysis_result.get('missing_skills', [])
        
        # Calculate detailed skill analysis
        skill_analysis = self._analyze_skills_detailed(matched_skills, missing_skills)
        
        # Calculate category scores with weights
        category_analysis = self._analyze_categories_detailed(
            similarity_scores, 
            llm_analysis.get('category_scores', {}),
            matched_skills,
            skill_analysis
        )
        
        # Calculate overall score with penalties
        overall_score = self._calculate_weighted_score(
            skill_analysis,
            category_analysis,
            llm_analysis
        )
        
        # Generate detailed recommendations
        recommendations = self._generate_detailed_recommendations(
            overall_score,
            skill_analysis,
            category_analysis,
            llm_analysis
        )
        
        # Calculate confidence level
        confidence = self._calculate_confidence_detailed(
            analysis_result,
            skill_analysis,
            category_analysis
        )
        
        return {
            "overall_score": overall_score,
            "category_scores": category_analysis['scores'],
            "skill_match_score": skill_analysis['overall_score'],
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "recommendations": recommendations,
            "confidence_level": confidence,
            "detailed_analysis": {
                "skill_breakdown": skill_analysis,
                "category_breakdown": category_analysis,
                "strengths": self._identify_strengths(skill_analysis, category_analysis),
                "improvement_areas": self._identify_improvements(skill_analysis, category_analysis)
            }
        }
    
    def _analyze_skills_detailed(self, matched_skills: List[Dict], missing_skills: List[str]) -> Dict:
        """Detailed skill analysis with level matching"""
        analysis = {
            'total_required': len(matched_skills) + len(missing_skills),
            'total_matched': len(matched_skills),
            'mandatory_matched': 0,
            'mandatory_missing': 0,
            'level_matches': {'perfect': 0, 'acceptable': 0, 'mismatched': 0},
            'weighted_score': 0,
            'overall_score': 0,
            'by_category': {}
        }
        
        if analysis['total_required'] == 0:
            return analysis
        
        # Analyze matched skills
        total_weight = 0
        weighted_sum = 0
        
        for skill in matched_skills:
            weight = skill.get('weight', 50)
            category = skill.get('category', 'general')
            
            # Track by category
            if category not in analysis['by_category']:
                analysis['by_category'][category] = {
                    'matched': 0, 'total': 0, 'mandatory_matched': 0, 'score': 0
                }
            
            analysis['by_category'][category]['matched'] += 1
            analysis['by_category'][category]['total'] += 1
            
            # Check if mandatory
            if skill.get('is_mandatory', False):
                analysis['mandatory_matched'] += 1
                analysis['by_category'][category]['mandatory_matched'] += 1
                weight *= 2  # Double weight for mandatory skills
            
            # TODO: Implement level matching logic here
            # For now, assume perfect match
            analysis['level_matches']['perfect'] += 1
            
            weighted_sum += weight
            total_weight += weight
        
        # Analyze missing skills (assuming they're mandatory)
        for skill in missing_skills:
            analysis['mandatory_missing'] += 1
            total_weight += 100  # High weight for missing mandatory skills
        
        # Calculate scores
        if total_weight > 0:
            analysis['weighted_score'] = (weighted_sum / total_weight) * 100
        
        # Apply penalties for missing mandatory skills
        penalty = analysis['mandatory_missing'] * self.mandatory_penalty * 10
        analysis['overall_score'] = max(0, analysis['weighted_score'] - penalty)
        
        # Calculate category scores
        for category, data in analysis['by_category'].items():
            if data['total'] > 0:
                data['score'] = (data['matched'] / data['total']) * 100
        
        return analysis
    
    def _analyze_categories_detailed(self, similarity_scores: Dict, llm_scores: Dict, 
                                   matched_skills: List[Dict], skill_analysis: Dict) -> Dict:
        """Detailed category analysis"""
        analysis = {
            'scores': {},
            'weights': {},
            'contributions': {},
            'total_weight': 0
        }
        
        # Get all categories
        categories = set()
        for key in similarity_scores:
            if key.startswith('category_'):
                categories.add(key.replace('category_', ''))
        for cat in llm_scores:
            categories.add(cat)
        for skill in matched_skills:
            if 'category' in skill:
                categories.add(skill['category'])
        
        # Analyze each category
        for category in categories:
            # Get various scores
            similarity = similarity_scores.get(f'category_{category}', 0) * 100
            llm_score = llm_scores.get(category, 0)
            skill_score = skill_analysis['by_category'].get(category, {}).get('score', 0)
            
            # Calculate weighted category score
            category_score = (
                similarity * 0.3 +      # 30% from embeddings
                llm_score * 0.5 +       # 50% from LLM analysis
                skill_score * 0.2       # 20% from skill matching
            )
            
            analysis['scores'][category] = min(100, max(0, category_score))
            
            # Track contributions
            analysis['contributions'][category] = {
                'similarity': similarity,
                'llm': llm_score,
                'skills': skill_score
            }
        
        return analysis
    
    def _calculate_weighted_score(self, skill_analysis: Dict, category_analysis: Dict, 
                                llm_analysis: Dict) -> float:
        """Calculate final weighted score"""
        # Get component scores
        skill_score = skill_analysis['overall_score']
        
        # Average category scores
        if category_analysis['scores']:
            category_avg = np.mean(list(category_analysis['scores'].values()))
        else:
            category_avg = 0
        
        # LLM overall score
        llm_overall = llm_analysis.get('overall_match', 0)
        
        # Apply weights
        weighted_score = (
            skill_score * self.skill_match_weight +
            category_avg * self.experience_weight +
            llm_overall * self.context_weight
        )
        
        # Apply additional adjustments
        if llm_analysis.get('recommendation', 0) <= 3:
            # Low recommendation from LLM suggests issues
            weighted_score *= 0.8
        elif llm_analysis.get('recommendation', 0) >= 8:
            # High recommendation is a positive signal
            weighted_score *= 1.1
        
        return min(100, max(0, weighted_score))
    
    def _generate_detailed_recommendations(self, overall_score: float, skill_analysis: Dict,
                                         category_analysis: Dict, llm_analysis: Dict) -> List[str]:
        """Generate comprehensive recommendations"""
        recommendations = []
        
        # Overall recommendation based on score
        if overall_score >= 85:
            recommendations.append("⭐ Exceptional candidate - Strongly recommended for immediate consideration")
        elif overall_score >= 70:
            recommendations.append("✅ Strong candidate - Well-suited for the position with minor gaps")
        elif overall_score >= 55:
            recommendations.append("🔍 Promising candidate - Consider for interview with focus on gap areas")
        elif overall_score >= 40:
            recommendations.append("⚠️ Potential candidate - Significant development needed in key areas")
        else:
            recommendations.append("❌ Not recommended - Major gaps in required qualifications")
        
        # Skill-based recommendations
        if skill_analysis['mandatory_missing'] > 0:
            recommendations.append(f"🚨 Missing {skill_analysis['mandatory_missing']} mandatory skill(s) - Critical gap")
        
        if skill_analysis['mandatory_matched'] > 0:
            match_rate = (skill_analysis['mandatory_matched'] / 
                         (skill_analysis['mandatory_matched'] + skill_analysis['mandatory_missing'])) * 100
            if match_rate >= 80:
                recommendations.append(f"✓ Meets {match_rate:.0f}% of mandatory requirements")
        
        # Category-specific recommendations
        strong_categories = []
        weak_categories = []
        
        for category, score in category_analysis['scores'].items():
            if score >= 75:
                strong_categories.append(category)
            elif score < 50:
                weak_categories.append(category)
        
        if strong_categories:
            recommendations.append(f"💪 Strong performance in: {', '.join(strong_categories[:3])}")
        
        if weak_categories:
            recommendations.append(f"📚 Development needed in: {', '.join(weak_categories[:3])}")
        
        # LLM insights
        if llm_analysis.get('strengths'):
            for strength in llm_analysis['strengths'][:2]:
                recommendations.append(f"➕ {strength}")
        
        if llm_analysis.get('gaps'):
            for gap in llm_analysis['gaps'][:2]:
                recommendations.append(f"➖ {gap}")
        
        # Actionable next steps
        if overall_score >= 55:
            recommendations.append("Next step: Schedule technical interview to validate skills")
        elif overall_score >= 40:
            recommendations.append("Next step: Consider for junior position or training program")
        
        return recommendations
    
    def _calculate_confidence_detailed(self, analysis_result: Dict, skill_analysis: Dict,
                                     category_analysis: Dict) -> float:
        """Calculate detailed confidence level"""
        confidence_factors = []
        
        # Data completeness factors
        if analysis_result.get('similarity_scores'):
            confidence_factors.append(0.2)
        
        if analysis_result.get('llm_analysis') and analysis_result['llm_analysis'].get('category_scores'):
            confidence_factors.append(0.3)
        
        # Skill matching confidence
        if skill_analysis['total_matched'] > 5:
            confidence_factors.append(0.2)
        elif skill_analysis['total_matched'] > 2:
            confidence_factors.append(0.1)
        
        # Category coverage
        if len(category_analysis['scores']) > 3:
            confidence_factors.append(0.2)
        elif len(category_analysis['scores']) > 1:
            confidence_factors.append(0.1)
        
        # LLM analysis quality
        llm_analysis = analysis_result.get('llm_analysis', {})
        if llm_analysis.get('justification'):
            confidence_factors.append(0.1)
        
        return min(100, sum(confidence_factors) * 100)
    
    def _identify_strengths(self, skill_analysis: Dict, category_analysis: Dict) -> List[str]:
        """Identify candidate strengths"""
        strengths = []
        
        # Skill-based strengths
        if skill_analysis['overall_score'] >= 70:
            strengths.append("Strong skill alignment with position requirements")
        
        if skill_analysis['mandatory_matched'] > skill_analysis['mandatory_missing']:
            strengths.append("Meets majority of mandatory requirements")
        
        # Category-based strengths
        for category, score in category_analysis['scores'].items():
            if score >= 80:
                strengths.append(f"Excellent match in {category}")
        
        return strengths[:5]  # Limit to top 5
    
    def _identify_improvements(self, skill_analysis: Dict, category_analysis: Dict) -> List[str]:
        """Identify areas for improvement"""
        improvements = []
        
        # Skill gaps
        if skill_analysis['mandatory_missing'] > 0:
            improvements.append(f"Need to acquire {skill_analysis['mandatory_missing']} mandatory skill(s)")
        
        # Level mismatches
        if skill_analysis['level_matches']['mismatched'] > 0:
            improvements.append("Skill level advancement needed in some areas")
        
        # Category gaps
        for category, score in category_analysis['scores'].items():
            if score < 40:
                improvements.append(f"Significant gap in {category}")
            elif score < 60:
                improvements.append(f"Moderate improvement needed in {category}")
        
        return improvements[:5]  # Limit to top 5