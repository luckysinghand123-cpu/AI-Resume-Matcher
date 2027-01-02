import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
model = SentenceTransformer('all-MiniLM-L6-v2')


st.title("AI Resume Matcher")
st.write("Welcome to AI Resume Matcher!")
st.subheader("Upload Your Resume")
resume = st.file_uploader(
    "Choose your resume (PDF)",
    type=["pdf"]
)

if resume is not None:
    reader = PdfReader(resume)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    st.subheader("Extracted Resume Text")
    st.write(text)
st.subheader("Enter Job Description")
job_description = st.text_area(
    "Paste the job description here",height=200)
if job_description:
    st.write("Job description added successfully!")
if resume is not None and job_description:
    st.subheader("Resume Matching")
    documents = [text, job_description]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(documents)
    similarity = cosine_similarity(tfidf_matrix[0:1],
                                   tfidf_matrix[1:2])
    match_percentage = similarity[0][0]*100
    st.success(f"Resume Matched:{match_percentage: .2f}%")

    resume_embedding = model.encode([text])
    job_embedding = model.encode([job_description])
    semantic_similarity = cosine_similarity(resume_embedding,job_embedding)
    semantic_percentage = semantic_similarity[0][0] * 100
    st.subheader("Semantic Match Score")
    st.success(f"Semantic Match:{semantic_percentage:.2f}%")


skills = [
    "python",
    "machine learning",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "sql",
    "git",
    "github",
    "data visualization",
    "java",
    
]
if resume is not None and job_description:
    resume_text = text.lower()
    job_text = job_description.lower()
    matching_skills=[]
    missing_skills=[]

    for skill in skills:
        if skill in job_text:
            if skill in resume_text:
                matching_skills.append(skill)
            else:
                missing_skills.append(skill)
    st.subheader("✅Matching skills")
    st.write(matching_skills)
    st.subheader("❌Missing skills")
    st.write(missing_skills) 
    for skill in missing_skills:
        st.error(skill)

    total_skills = len(matching_skills)+len(missing_skills)
    if total_skills > 0:
        skill_percentage = (len(matching_skills)/total_skills)*100
    else:
        skill_percentage = 0
    st.subheader("Skill Match Percentage")

    st.subheader("📊 Skill Summary")
    st.write("Total Required Skills:", total_skills)
    st.write("Matching Skills:", len(matching_skills))
    st.write("Missing Skills:", len(missing_skills))

    st.write(f"{skill_percentage:.2f}%")
    st.progress(skill_percentage/100)













