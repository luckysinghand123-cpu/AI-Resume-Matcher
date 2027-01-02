# AI Resume Matcher – Version 3.0

An AI-powered Resume Matcher built using Python and Streamlit. It analyzes resumes against job descriptions using traditional text similarity and AI-based semantic similarity.

## Features

- **PDF Resume Upload:** Upload a resume in PDF format.
- **TF-IDF Matching:** Calculates text similarity between the resume and job description.
- **Semantic Matching:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to compare the meaning of resume and job description text.
- **Matching Skills Detection:** Identifies skills present in the resume.
- **Missing Skills Detection:** Highlights skills that may be missing.
- **Skill Match Percentage:** Displays the percentage of detected matching skills.
- **Skill Summary Dashboard:** Presents the matching results clearly.

## Technologies Used

- Python
- Streamlit
- PyPDF
- Scikit-learn
- Sentence Transformers
- TF-IDF
- Cosine Similarity

## Installation

Install the required libraries:

```bash
py -m pip install streamlit pypdf scikit-learn sentence-transformers
```

## How to Run

Run the application from the project folder:

```bash
py -m streamlit run app.py.py
```

If your file is named `app.py`, use that filename in the command instead.

## How It Works

1. Upload your resume in PDF format.
2. Paste the job description.
3. The application extracts text from the resume.
4. TF-IDF calculates traditional text similarity.
5. Sentence Transformers calculates semantic similarity.
6. The application identifies matching and missing skills.
7. View the matching scores and skill summary.

## Project Version

**Version 3.0 – Semantic Resume Matching**

This is an educational portfolio project developed to practice Python, machine learning, NLP, and AI application development.

*Note: Similarity scores are text-comparison measures, not guarantees of job suitability or hiring success. Skill detection depends on the application's predefined skill list.*

## Created By

Lucky Singh  
First-Year BSc Artificial Intelligence & Machine Learning Student
