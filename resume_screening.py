"""
Resume Screening AI using NLP
Matches resumes against job descriptions using TF-IDF and Cosine Similarity
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ─────────────────────────────────────────────
# STEP 1: Sample Data — Resumes & Job Descriptions
# ─────────────────────────────────────────────

resumes = {
    "Alice Johnson": """
        Experienced Python developer with 4 years in machine learning and data science.
        Skilled in scikit-learn, pandas, numpy, TensorFlow, and NLP techniques.
        Built recommendation systems and text classification models.
        Bachelor's degree in Computer Science. Strong communication skills.
    """,
    "Bob Smith": """
        Frontend web developer with 3 years experience in React, JavaScript, HTML, CSS.
        Worked on responsive UI design and REST API integration.
        Familiar with Git, Agile methodology, and cross-browser compatibility.
        Degree in Information Technology.
    """,
    "Carol White": """
        Data analyst with expertise in SQL, Excel, Tableau, and Power BI.
        Experience in data cleaning, visualization, and business reporting.
        Worked with Python for basic data manipulation using pandas.
        MBA with focus on business analytics.
    """,
    "David Lee": """
        Machine learning engineer with 5 years experience. Proficient in Python,
        deep learning frameworks like PyTorch and TensorFlow, computer vision,
        and natural language processing. Published research in NLP.
        MS in Artificial Intelligence.
    """,
    "Eva Martinez": """
        Backend developer skilled in Java, Spring Boot, microservices, and REST APIs.
        Experience with Docker, Kubernetes, and CI/CD pipelines.
        Strong knowledge of databases: MySQL, PostgreSQL, MongoDB.
        Bachelor's in Software Engineering.
    """,
    "Frank Chen": """
        Junior Python developer with internship experience in data science projects.
        Familiar with pandas, numpy, matplotlib, and basic machine learning concepts.
        Completed online courses in AI and ML. Eager to learn and grow.
        Final year Computer Science student.
    """,
    "Grace Kim": """
        NLP researcher with expertise in text mining, sentiment analysis, and
        transformer models (BERT, GPT). Published papers on language models.
        Proficient in Python, HuggingFace, spaCy, and NLTK.
        PhD in Computational Linguistics.
    """,
    "Henry Brown": """
        DevOps engineer with 6 years experience in AWS, Azure, Terraform, Ansible.
        Expert in CI/CD, infrastructure automation, and cloud architecture.
        Strong scripting skills in Bash and Python.
        Certified AWS Solutions Architect.
    """,
}

job_descriptions = {
    "Data Scientist": """
        Looking for a Data Scientist with strong Python skills and experience in
        machine learning, NLP, and data analysis. Must know scikit-learn, pandas,
        numpy, and TensorFlow. Experience with text classification and recommendation
        systems is a plus. MS or PhD preferred.
    """,
    "Python Backend Developer": """
        Seeking a Python backend developer with experience in REST APIs, databases,
        and server-side development. Knowledge of Django or Flask, SQL, Docker,
        and microservices architecture required. Good communication skills needed.
    """,
    "ML Engineer": """
        Hiring a Machine Learning Engineer with deep learning expertise. Must have
        hands-on experience with PyTorch or TensorFlow, NLP, and computer vision.
        Strong Python programming skills required. Research background is a plus.
        Experience deploying ML models to production preferred.
    """,
}


# ─────────────────────────────────────────────
# STEP 2: Text Preprocessing
# ─────────────────────────────────────────────

# Basic English stopwords (no external download needed)
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "i", "me", "my", "we", "our", "you", "your",
    "he", "she", "it", "they", "them", "this", "that", "these", "those",
    "as", "by", "from", "up", "about", "into", "through", "during", "also"
}

def preprocess(text):
    """Lowercase, remove special characters, and strip stopwords."""
    text = text.lower()                          # convert to lowercase
    text = re.sub(r"[^a-z\s]", "", text)         # remove non-alphabetic chars
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]  # remove stopwords
    return " ".join(words)


# ─────────────────────────────────────────────
# STEP 3: Vectorization using TF-IDF
# ─────────────────────────────────────────────

def vectorize_and_score(job_desc_text, resume_dict):
    """
    Converts job description and resumes to TF-IDF vectors,
    then computes cosine similarity scores.
    Returns a sorted DataFrame of candidates with their match %.
    """
    # Preprocess all texts
    processed_job = preprocess(job_desc_text)
    processed_resumes = {name: preprocess(text) for name, text in resume_dict.items()}

    # Combine job description + all resumes into one list for vectorization
    candidate_names = list(processed_resumes.keys())
    all_texts = [processed_job] + [processed_resumes[name] for name in candidate_names]

    # Fit TF-IDF on all texts together
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    # Job description is index 0; resumes are index 1 onwards
    job_vector = tfidf_matrix[0]
    resume_vectors = tfidf_matrix[1:]

    # Compute cosine similarity between job description and each resume
    scores = cosine_similarity(job_vector, resume_vectors).flatten()

    # Convert to percentage and build a DataFrame
    results = pd.DataFrame({
        "Candidate": candidate_names,
        "Match Score (%)": (scores * 100).round(2)
    })

    # Rank by score descending
    results = results.sort_values("Match Score (%)", ascending=False).reset_index(drop=True)
    results.index += 1  # start ranking from 1
    return results


# ─────────────────────────────────────────────
# STEP 4: Display Results
# ─────────────────────────────────────────────

def display_results(job_title, results, top_n=3):
    """Prints a formatted table of results and highlights top matches."""
    print("\n" + "=" * 55)
    print(f"  Job Role : {job_title}")
    print("=" * 55)
    print(f"{'Rank':<6} {'Candidate':<20} {'Match Score (%)'}")
    print("-" * 55)
    for rank, row in results.iterrows():
        print(f"{rank:<6} {row['Candidate']:<20} {row['Match Score (%)']:.2f}%")
    print("-" * 55)

    print(f"\n  Top {top_n} Best Matching Resumes:")
    for i, row in results.head(top_n).iterrows():
        print(f"  {i}. {row['Candidate']} — {row['Match Score (%)']:.2f}% match")
    print("=" * 55)


# ─────────────────────────────────────────────
# STEP 5: Main Program
# ─────────────────────────────────────────────

def main():
    print("\n╔══════════════════════════════════════════════════╗")
    print("║        Resume Screening AI — NLP Matcher         ║")
    print("╚══════════════════════════════════════════════════╝")

    print("\nChoose a job description to screen resumes against:\n")
    job_list = list(job_descriptions.keys())
    for i, title in enumerate(job_list, 1):
        print(f"  {i}. {title}")
    print(f"  {len(job_list) + 1}. Enter a custom job description")

    # Get user choice
    while True:
        try:
            choice = int(input("\nEnter your choice (number): "))
            if 1 <= choice <= len(job_list) + 1:
                break
            print(f"  Please enter a number between 1 and {len(job_list) + 1}.")
        except ValueError:
            print("  Invalid input. Please enter a number.")

    # Determine job title and description
    if choice <= len(job_list):
        job_title = job_list[choice - 1]
        job_desc = job_descriptions[job_title]
    else:
        job_title = "Custom Job"
        print("\nPaste your job description below (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        job_desc = " ".join(lines)
        if not job_desc.strip():
            print("No description entered. Using default Data Scientist role.")
            job_title = "Data Scientist"
            job_desc = job_descriptions["Data Scientist"]

    # Run screening
    results = vectorize_and_score(job_desc, resumes)
    display_results(job_title, results, top_n=3)


if __name__ == "__main__":
    main()
