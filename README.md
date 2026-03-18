<div align="center">

# 🤖 Resume Screening AI

### NLP-powered resume matcher that ranks candidates against job descriptions using TF-IDF & Cosine Similarity

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-brightgreen?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)

</div>

---

## 📌 What is this?

**Resume Screening AI** is a beginner-friendly machine learning project that automates the process of matching resumes to job descriptions. It uses **Natural Language Processing (NLP)** to understand text, convert it into numbers, and rank candidates by how well they fit a role — just like a real ATS (Applicant Tracking System).

> No datasets to download. No APIs needed. Just run and go.

---

## ✨ Features

- 📄 **8 sample resumes** built into the code — no external files needed
- 💼 **3 pre-loaded job descriptions** (Data Scientist, ML Engineer, Backend Dev)
- ✍️ **Custom job description input** — paste any JD directly in the terminal
- 🔢 **TF-IDF Vectorization** — converts text into meaningful numerical vectors
- 📐 **Cosine Similarity** — measures how closely a resume matches a job description
- 📊 **Percentage match scores** — easy to interpret results
- 🧹 **Text preprocessing** — lowercase, punctuation removal, stopword filtering
- 🏆 **Ranked output** — top 3 best-matching candidates highlighted

---

## 🧠 How It Works

```
Resume Text ──┐
              ├──► Preprocessing ──► TF-IDF Vectors ──► Cosine Similarity ──► Ranked Results
Job Desc   ──┘
```

| Step | Technique | Purpose |
|------|-----------|---------|
| Text Cleaning | Regex + Stopwords | Remove noise from raw text |
| Vectorization | TF-IDF | Convert words to weighted numbers |
| Matching | Cosine Similarity | Measure angle between vectors |
| Ranking | Sorted DataFrame | Show best candidates first |

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/suhas152/resume-screening-model.git
cd resume-screening-model
```

### 2. Install dependencies

```bash
pip install pandas scikit-learn numpy
```

### 3. Run the program

```bash
python resume_screening.py
```

---

## 🖥️ Sample Output

```
╔══════════════════════════════════════════════════╗
║        Resume Screening AI — NLP Matcher         ║
╚══════════════════════════════════════════════════╝

Choose a job description to screen resumes against:

  1. Data Scientist
  2. Python Backend Developer
  3. ML Engineer
  4. Enter a custom job description

Enter your choice (number): 1

=======================================================
  Job Role : Data Scientist
=======================================================
Rank   Candidate            Match Score (%)
-------------------------------------------------------
1      Alice Johnson        44.35%
2      David Lee            19.94%
3      Carol White          17.05%
4      Frank Chen           15.91%
5      Grace Kim            13.62%
6      Henry Brown          8.27%
7      Eva Martinez         4.54%
8      Bob Smith            2.21%
-------------------------------------------------------

  Top 3 Best Matching Resumes:
  1. Alice Johnson — 44.35% match
  2. David Lee — 19.94% match
  3. Carol White — 17.05% match
=======================================================
```

---

## 📁 Project Structure

```
resume-screening-model/
│
├── resume_screening.py   # Main script — all logic in one file
└── README.md             # You're reading it
```

---

## 🛠️ Tech Stack

| Library | Usage |
|---------|-------|
| `pandas` | DataFrame for storing and sorting results |
| `scikit-learn` | TfidfVectorizer + cosine_similarity |
| `numpy` | Numerical operations |
| `re` | Regex-based text cleaning |

---

## 💡 Concepts You'll Learn

- What **TF-IDF** is and why it's used in NLP
- How **Cosine Similarity** measures text relevance
- Basic **text preprocessing** (stopwords, normalization)
- Using **pandas** for ranking and display
- Building an **interactive CLI** in Python

---

## 🔮 Possible Improvements

- [ ] Add a web UI with Streamlit
- [ ] Support PDF resume uploads
- [ ] Use BERT embeddings for deeper semantic matching
- [ ] Export results to CSV
- [ ] Add skill extraction and keyword highlighting

---

## 👨‍💻 Author

**Suhas** — built as a beginner AI/ML project to demonstrate NLP-based resume screening.

---

<div align="center">

⭐ If you found this useful, give it a star!

</div>
