# nlp_model.py - TF-IDF + Cosine Similarity CV Eşleştirme Modeli

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pydantic import BaseModel
from typing import List
import re


class CVResult(BaseModel):
    name: str
    score: int
    matched_skills: List[str]
    missing_skills: List[str]
    explanation: str


class CVMatcher:
    """
    TF-IDF vektörizasyonu ve Cosine Similarity kullanarak
    CV ile iş tanımı arasındaki benzerliği hesaplar.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),      # Unigram + bigram
            min_df=1,
            max_features=5000
        )

    def _build_job_description(self, position: str, skills: List[str]) -> str:
        """
        Seçilen skill'leri iş tanımı metnine dönüştürür.
        """
        skill_text = " ".join(skills)
        return (
            f"Looking for a {position} with expertise in {skill_text}. "
            f"Required skills: {skill_text}. "
            f"The ideal candidate has strong experience with {skill_text}."
        )

    def _preprocess(self, text: str) -> str:
        """Metni temizler ve normalizer."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s+#.]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _check_skills(self, cv_text: str, skills: List[str]):
        """
        CV metninde hangi skill'lerin geçtiğini kontrol eder.
        Returns: (matched, missing)
        """
        cv_lower = cv_text.lower()
        matched = []
        missing = []

        for skill in skills:
            # Skill adını normalize et ve ara
            skill_lower = skill.lower()
            # Exact match veya partial match
            if skill_lower in cv_lower or skill_lower.replace(" ", "") in cv_lower.replace(" ", ""):
                matched.append(skill)
            else:
                missing.append(skill)

        return matched, missing

    def _generate_explanation(
        self,
        score: int,
        matched: List[str],
        missing: List[str],
        position: str
    ) -> str:
        """Puan açıklaması üretir."""
        match_rate = len(matched) / max(len(matched) + len(missing), 1) * 100

        if score >= 75:
            level = "Güçlü uyum"
            comment = "Aday pozisyon için gerekli yetkinliklerin büyük çoğunluğuna sahip."
        elif score >= 50:
            level = "Orta uyum"
            comment = "Aday bazı kritik yeteneklere sahip, ancak eksikler mevcut."
        else:
            level = "Düşük uyum"
            comment = "Aday pozisyon gereksinimlerinin önemli bir kısmını karşılamıyor."

        return (
            f"{level} (Skor: {score}/100). "
            f"Eşleşen yetenek oranı: %{match_rate:.0f}. "
            f"{comment}"
        )

    def evaluate(
        self,
        cv_text: str,
        position: str,
        required_skills: List[str],
        cv_name: str = "CV"
    ) -> CVResult:
        """
        CV'yi iş tanımına göre değerlendirir ve skor üretir.

        Workflow:
        1. CV metni + job description metni oluştur
        2. TF-IDF vektörizasyonu uygula
        3. Cosine similarity hesapla
        4. Skill eşleşmesini kontrol et
        5. Hibrit skor üret: %60 TF-IDF + %40 skill match
        """
        # Job description oluştur
        job_desc = self._build_job_description(position, required_skills)

        # Metinleri temizle
        cv_clean = self._preprocess(cv_text)
        job_clean = self._preprocess(job_desc)

        # TF-IDF vektörizasyonu
        try:
            tfidf_matrix = self.vectorizer.fit_transform([cv_clean, job_clean])
            cv_vector = tfidf_matrix[0]
            job_vector = tfidf_matrix[1]

            # Cosine similarity (0.0 - 1.0)
            similarity = cosine_similarity(cv_vector, job_vector)[0][0]
            tfidf_score = similarity * 100  # 0-100 aralığına çevir
        except Exception:
            tfidf_score = 0.0

        # Skill eşleşme skoru
        matched, missing = self._check_skills(cv_text, required_skills)
        skill_match_rate = len(matched) / max(len(required_skills), 1)
        skill_score = skill_match_rate * 100

        # Hibrit skor: %60 TF-IDF semantic, %40 exact skill match
        final_score = int(tfidf_score * 0.6 + skill_score * 0.4)
        final_score = max(0, min(100, final_score))  # 0-100 clamp

        explanation = self._generate_explanation(final_score, matched, missing, position)

        return CVResult(
            name=cv_name,
            score=final_score,
            matched_skills=matched,
            missing_skills=missing,
            explanation=explanation
        )


# ── Test ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    matcher = CVMatcher()

    cv_sample = """
    Ahmet Yılmaz - Senior Software Developer
    5 years of experience in full-stack development.
    Skills: Python, Django, React, TypeScript, PostgreSQL, Docker, Git, REST API
    Projects: Built e-commerce platform with React and Django REST framework.
    """

    result = matcher.evaluate(
        cv_text=cv_sample,
        position="Software Developer",
        required_skills=["Python", "React", "SQL", "Docker", "Node.js"],
        cv_name="Ahmet_Yilmaz.pdf"
    )

    print(f"Skor: {result.score}")
    print(f"Eşleşen: {result.matched_skills}")
    print(f"Eksik:   {result.missing_skills}")
    print(f"Açıklama: {result.explanation}")
