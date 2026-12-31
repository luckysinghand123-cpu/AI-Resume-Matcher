import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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
    math_percentage = similarity[0][0]*100
    st.success(f"Resume Matched:{math_percentage: .2f}%")









