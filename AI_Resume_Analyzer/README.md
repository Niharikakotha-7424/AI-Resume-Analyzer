# AI Resume Analyzer

An AI-powered Resume Analyzer built using Python, Streamlit, Natural Language Processing (NLP), and Machine Learning.

The application analyzes resumes against job descriptions, identifies matching and missing skills, estimates resume compatibility, and predicts suitable job roles using machine learning models.

## Features

- **Resume Parsing:** Supports PDF and DOCX resume uploads.
- **ATS Compatibility Estimate:** Calculates an experimental compatibility score.
- **Keyword Matching:** Identifies matching and missing skills.
- **Text Similarity:** Uses TF-IDF and Cosine Similarity.
- **Job Role Classification:** Predicts possible job roles using Machine Learning.
- **ML Model Comparison:** Compares Logistic Regression and Naive Bayes.
- **Model Evaluation:** Displays Accuracy, Precision, Recall, and F1-score.
- **Confusion Matrix:** Visualizes classification performance.
- **Skill Gap Analysis:** Identifies skills missing from the job description.
- **Recommendations:** Provides suggestions for improving resume relevance.
- **PDF Report:** Generates a downloadable resume analysis report.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Cosine Similarity |
| ML Algorithms | Logistic Regression, Naive Bayes |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Resume Parsing | PyPDF, Python-docx |
| PDF Generation | ReportLab |

## Machine Learning Approach

The project uses two classification algorithms:

1. Logistic Regression
2. Multinomial Naive Bayes

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The application selects a model based on its F1-score on the demonstration dataset.

**Dataset Limitation:** The current job-role classification model uses a small, handcrafted demonstration dataset. Its evaluation metrics are experimental and should not be interpreted as real-world classification performance.

## Project Structure

```text
AI_Resume_Analyzer/
│
├── app.py
├── requirements.txt
├── README.md
│
└── Other project files (if added)
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd AI_Resume_Analyzer
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Upload a PDF or DOCX resume.
2. Paste the target job description.
3. Click **Analyze Resume**.
4. Review the ATS compatibility estimate.
5. Explore matched and missing keywords.
6. View the predicted job roles.
7. Compare machine learning model metrics.
8. Review the confusion matrix.
9. Download the PDF analysis report.

## Important Disclaimer

This is an educational and experimental project. The ATS compatibility score is an internally calculated estimate, not an official score from a commercial ATS platform. Job-role predictions are experimental and should not be used as hiring decisions.

## Future Enhancements

- Train and validate models using a larger labelled resume dataset.
- Improve job-role classification performance.
- Add more job categories and skill domains.
- Integrate advanced NLP techniques.
- Improve resume recommendations.
- Deploy the application online.

## Author

AI Resume Analyzer — Machine Learning and Full Stack Project.