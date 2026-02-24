import streamlit as st
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="AI Resume Analyzer", layout="wide")

st.title("🚀 AI Resume Analyzer")
st.markdown("### Compare your Resume with Job Description using NLP")

# ----------------------------
# IMPORTANT SKILLS LIST
# ----------------------------
important_skills = [
    "python", "java", "sql", "mysql", "mongodb",
    "machine learning", "data structures", "algorithms",
    "html", "css", "javascript", "react", "angular",
    "aws", "azure", "docker", "git", "rest api",
    "node", "flask", "django"
]

# ----------------------------
# PDF TEXT EXTRACTION
# ----------------------------
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + " "
    return text

# ----------------------------
# TEXT CLEANING FUNCTION
# ----------------------------
def clean_text(text):
    text = text.replace("\n", " ")
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.lower().strip()
    return text

# ----------------------------
# FILE UPLOAD
# ----------------------------
uploaded_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("📝 Paste Full Job Description Here")

# ----------------------------
# MAIN LOGIC
# ----------------------------
if uploaded_file and job_description:

    resume_text = extract_text_from_pdf(uploaded_file)

    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(job_description)

    # Word Counts
    resume_word_count = len(resume_clean.split())
    jd_word_count = len(jd_clean.split())

    col1, col2 = st.columns(2)
    col1.metric("Resume Word Count", resume_word_count)
    col2.metric("JD Word Count", jd_word_count)

    # ----------------------------
    # TF-IDF Similarity
    # ----------------------------
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([resume_clean, jd_clean])
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])
    match_percentage = round(similarity[0][0] * 100, 2)

    # Score Indicator
    st.markdown("## 🎯 Overall Match Score")

    if match_percentage < 30:
        st.error(f"🔴 Match Score: {match_percentage}% (Low Match)")
    elif 30 <= match_percentage < 60:
        st.warning(f"🟡 Match Score: {match_percentage}% (Medium Match)")
    else:
        st.success(f"🟢 Match Score: {match_percentage}% (High Match)")

    # Progress Bar
    st.progress(match_percentage / 100)

    # Category Label
    if match_percentage < 30:
        st.caption("📌 Overall Recommendation: Needs Major Improvement")
    elif 30 <= match_percentage < 60:
        st.caption("📌 Overall Recommendation: Moderate Fit")
    else:
        st.caption("📌 Overall Recommendation: Strong Fit")

    # ----------------------------
    # SKILL EXTRACTION
    # ----------------------------
    resume_skill_matches = [skill for skill in important_skills if skill in resume_clean]
    jd_skill_matches = [skill for skill in important_skills if skill in jd_clean]

    missing_skills = list(set(jd_skill_matches) - set(resume_skill_matches))

    skill_match_percentage = 0
    if len(jd_skill_matches) > 0:
        skill_match_percentage = round((len(resume_skill_matches) / len(jd_skill_matches)) * 100, 2)

    st.markdown("## 🛠 Skill Analysis")

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("✅ Skills Found in Resume")
        st.write(resume_skill_matches)
        st.metric("Skill Match %", skill_match_percentage)

    with col4:
        st.subheader("⚠ Missing Important Skills")
        st.write(missing_skills)

    # ----------------------------
    # KEYWORD ANALYSIS
    # ----------------------------
    feature_names = vectorizer.get_feature_names_out()
    resume_vector = vectors[0].toarray()[0]
    jd_vector = vectors[1].toarray()[0]

    common_indices = [
        i for i in range(len(feature_names))
        if resume_vector[i] > 0 and jd_vector[i] > 0
    ]

    common_words = [feature_names[i] for i in common_indices]

    st.markdown("## 🔍 Keyword Analysis")

    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Matching Keywords")
        st.write(common_words[:20])

    with col6:
        jd_words = set(jd_clean.split())
        resume_words = set(resume_clean.split())
        missing_keywords = list(jd_words - resume_words)

        st.subheader("Missing Keywords (Top 20)")
        st.write(missing_keywords[:20])

    # ----------------------------
    # SMART SUGGESTIONS
    # ----------------------------
    st.markdown("## 🧠 Resume Improvement Suggestions")

    suggestions = []

    if match_percentage < 30:
        suggestions.append("🔹 Add more relevant keywords from the job description.")

    if skill_match_percentage < 50:
        suggestions.append("🔹 Include more technical skills mentioned in the JD.")

    if len(missing_skills) > 0:
        suggestions.append("🔹 Consider adding these important skills: " + ", ".join(missing_skills[:5]))

    if resume_word_count < 300:
        suggestions.append("🔹 Expand your resume with more project details and achievements.")

    if "project" not in resume_clean:
        suggestions.append("🔹 Add a Projects section with real-world implementations.")

    if "experience" not in resume_clean:
        suggestions.append("🔹 Include internship or practical experience.")

    if suggestions:
        for s in suggestions:
            st.write(s)
    else:
        st.success("🎉 Excellent! Your resume aligns well with this job description.")

# ----------------------------
# FOOTER
# ----------------------------
st.markdown("---")
st.markdown("### 🚀 Built with Python, Streamlit & NLP")
st.markdown("AI Resume Analyzer | Portfolio Project 2026")