
import streamlit as st
import re
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff

from io import BytesIO
from pypdf import PdfReader
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0e1726;
    color: white;
}

h1, h2, h3, h4, p, label {
    color: white !important;
}

.stMetric {
    background-color: #1c2940;
    padding: 15px;
    border-radius: 10px;
}

div[data-testid="stMetricValue"] {
    color: #55d6be;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
}

.stDownloadButton button {
    background-color: #059669;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------
# SKILLS DATABASE
# --------------------------------

SKILLS = [
    "python", "java", "c++", "sql",
    "machine learning", "deep learning",
    "artificial intelligence", "data science",
    "data analysis", "pandas", "numpy",
    "scikit-learn", "tensorflow", "pytorch",
    "nlp", "computer vision", "html", "css",
    "javascript", "react", "node.js",
    "flask", "django", "streamlit",
    "git", "github", "mysql", "mongodb",
    "power bi", "excel", "aws", "azure",
    "docker", "communication", "problem solving"
]


# --------------------------------
# ML TRAINING DATA
# DEMONSTRATION DATASET
# --------------------------------

TRAINING_DATA = {

    "Python Developer": [
        "python programming django flask api development "
        "software development object oriented programming",

        "python developer backend development django flask "
        "rest api programming",

        "python scripting automation software engineering "
        "database programming",

        "python coding data structures algorithms "
        "backend application development",

        "python programming flask django web application "
        "api development",

        "software developer python programming "
        "backend services automation",

        "python developer debugging testing "
        "application programming",

        "python programming object oriented design "
        "backend development",

        "python developer api integration "
        "software engineering",

        "python coding flask django database "
        "application development"
    ],

    "Data Scientist": [
        "data science statistics machine learning "
        "pandas numpy data visualization",

        "data scientist statistical analysis "
        "predictive modeling python",

        "data science exploratory data analysis "
        "statistics machine learning",

        "data scientist big data analytics "
        "pandas numpy visualization",

        "data analysis statistical modeling "
        "predictive analytics python",

        "data scientist machine learning "
        "statistical methods data visualization",

        "data science research analytics "
        "python statistics",

        "data scientist data preprocessing "
        "feature engineering analytics",

        "statistical analysis data science "
        "machine learning models",

        "data science python pandas numpy "
        "business analytics"
    ],

    "ML Engineer": [
        "machine learning deep learning tensorflow "
        "pytorch model deployment python",

        "ml engineer artificial intelligence "
        "neural networks model development",

        "machine learning engineer computer vision "
        "model training deployment",

        "deep learning nlp artificial intelligence "
        "machine learning algorithms",

        "ml engineer python tensorflow "
        "pytorch model optimization",

        "machine learning pipeline deployment "
        "model evaluation python",

        "artificial intelligence deep learning "
        "neural networks tensorflow",

        "ml engineer predictive models "
        "computer vision python",

        "machine learning model development "
        "deployment and monitoring",

        "deep learning python pytorch "
        "machine learning engineering"
    ],

    "Web Developer": [
        "html css javascript react "
        "frontend web development",

        "web developer frontend backend "
        "javascript html css",

        "react javascript node.js "
        "web application development",

        "frontend developer responsive websites "
        "html css javascript",

        "web development react node.js "
        "user interface design",

        "full stack developer javascript "
        "react database development",

        "html css frontend development "
        "web technologies",

        "web developer api integration "
        "javascript react",

        "frontend engineering responsive "
        "web application development",

        "react developer javascript "
        "html css web design"
    ],

    "Data Analyst": [
        "data analyst excel sql power bi "
        "data visualization reporting",

        "business intelligence data analysis "
        "sql dashboards excel",

        "data analyst reporting statistics "
        "power bi visualization",

        "sql excel data cleaning "
        "business analytics",

        "data analyst dashboard development "
        "reporting and visualization",

        "business analyst sql excel "
        "data interpretation",

        "data analysis reporting "
        "power bi dashboards",

        "data analyst database queries "
        "spreadsheet analysis",

        "data visualization sql "
        "business intelligence reporting",

        "data analyst excel power bi "
        "data processing"
    ]
}


# --------------------------------
# TRAIN AND EVALUATE ML MODELS
# --------------------------------

X = []
y = []

for role, examples in TRAINING_DATA.items():
    for example in examples:
        X.append(example)
        y.append(role)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


MODEL_FACTORIES = {
    "Logistic Regression": lambda: Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Naive Bayes": lambda: Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )),
        ("classifier", MultinomialNB())
    ])
}


evaluation_results = []
trained_models = {}

for model_name, factory in MODEL_FACTORIES.items():

    model = factory()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    evaluation_results.append({
        "Model": model_name,
        "Accuracy": round(
            accuracy_score(y_test, predictions) * 100, 2
        ),
        "Precision": round(
            precision_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ) * 100, 2
        ),
        "Recall": round(
            recall_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ) * 100, 2
        ),
        "F1 Score": round(
            f1_score(
                y_test, predictions,
                average="weighted",
                zero_division=0
            ) * 100, 2
        )
    })

    trained_models[model_name] = factory()


# Train final models using the complete demonstration dataset

for model in trained_models.values():
    model.fit(X, y)


evaluation_df = pd.DataFrame(evaluation_results)

best_model_name = evaluation_df.sort_values(
    "F1 Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]


# --------------------------------
# JOB ROLE PREDICTION
# --------------------------------

def predict_job_role(resume_text):

    probabilities = best_model.predict_proba(
        [resume_text]
    )[0]

    classes = best_model.classes_

    results = []

    for role, probability in zip(classes, probabilities):

        results.append({
            "role": role,
            "probability": round(
                float(probability) * 100, 2
            )
        })

    results.sort(
        key=lambda x: x["probability"],
        reverse=True
    )

    return results


# --------------------------------
# RESUME EXTRACTION
# --------------------------------

def extract_pdf(file):

    reader = PdfReader(BytesIO(file.getvalue()))

    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def extract_docx(file):

    document = Document(BytesIO(file.getvalue()))

    text = ""

    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                text += cell.text + " "

    return text


# --------------------------------
# SKILL EXTRACTION
# --------------------------------

def extract_skills(text):

    text = text.lower()

    found = []

    for skill in SKILLS:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill)
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):
            found.append(skill)

    return found


# --------------------------------
# TEXT SIMILARITY
# --------------------------------

def calculate_similarity(resume, job_description):

    if not resume.strip() or not job_description.strip():
        return 0.0

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        vectors = vectorizer.fit_transform([
            resume,
            job_description
        ])

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(float(similarity) * 100, 2)

    except ValueError:

        return 0.0


# --------------------------------
# ATS SECTION ANALYSIS
# --------------------------------

def analyze_sections(text):

    text = text.lower()

    sections = {
        "Education": [
            "education", "academic background"
        ],
        "Experience": [
            "experience", "work experience",
            "internship", "employment"
        ],
        "Skills": [
            "skills", "technical skills"
        ],
        "Projects": [
            "projects", "academic projects"
        ],
        "Certifications": [
            "certifications", "certificates"
        ]
    }

    results = {}

    for section, keywords in sections.items():

        results[section] = any(
            keyword in text
            for keyword in keywords
        )

    return results


# --------------------------------
# RECOMMENDATIONS
# --------------------------------

def generate_recommendations(
    missing,
    sections,
    similarity
):

    recommendations = []

    if missing:

        recommendations.append(
            "Review missing job-related skills and include "
            "them only if you genuinely have those skills."
        )

    for section, found in sections.items():

        if not found:

            recommendations.append(
                f"Consider adding a {section} section "
                "if relevant to your background."
            )

    if similarity < 40:

        recommendations.append(
            "Review the job description and tailor your "
            "resume to accurately reflect relevant experience."
        )

    if not recommendations:

        recommendations.append(
            "Your resume covers the detected sections and "
            "skills. Continue improving project descriptions."
        )

    return recommendations


# --------------------------------
# PDF REPORT GENERATION
# --------------------------------

def generate_pdf_report(result):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "AI Resume Analyzer Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(
            f"ATS Compatibility Estimate: "
            f"{result['ats_score']}%",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            f"Keyword Match: {result['keyword_score']}%",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Text Similarity: {result['similarity']}%",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Predicted Job Roles",
            styles["Heading2"]
        )
    )

    role_data = [
        ["Job Role", "Model Probability"]
    ]

    for item in result["role_predictions"]:
        role_data.append([
            item["role"],
            f"{item['probability']}%"
        ])

    content.append(
        Table(role_data)
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Matched Skills",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            ", ".join(result["matched"]) or "None",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Missing Skills",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            ", ".join(result["missing"]) or "None",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Section Analysis",
            styles["Heading2"]
        )
    )

    section_data = [["Section", "Detected"]]

    for section, found in result["sections"].items():

        section_data.append([
            section,
            "Yes" if found else "No"
        ])

    content.append(Table(section_data))

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Recommendations",
            styles["Heading2"]
        )
    )

    for recommendation in result["recommendations"]:

        content.append(
            Paragraph(
                "• " + recommendation,
                styles["Normal"]
            )
        )

        content.append(Spacer(1, 5))

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "Note: This is an experimental resume analysis "
            "tool. Its scores and model predictions are not "
            "official ATS results or hiring decisions.",
            styles["Italic"]
        )
    )

    pdf.build(content)

    buffer.seek(0)

    return buffer


# --------------------------------
# DASHBOARD HEADER
# --------------------------------

st.title("📄 AI Resume Analyzer")

st.markdown(
    "Smart ATS Analysis | Keyword Matching | "
    "Resume Insights | Machine Learning"
)

st.divider()


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.header("⚙️ About Project")

    st.write(
        "AI Resume Analyzer uses NLP and Machine Learning "
        "to analyze resumes against job descriptions."
    )

    st.subheader("Features")

    st.write("✔ Resume Parsing")
    st.write("✔ ATS Compatibility Estimate")
    st.write("✔ Keyword Matching")
    st.write("✔ ML Job Role Prediction")
    st.write("✔ Model Comparison")
    st.write("✔ PDF Report")

    st.divider()

    st.caption(
        "Experimental educational project"
    )


# --------------------------------
# INPUT SECTION
# --------------------------------

st.header("📤 Upload Resume")

uploaded_file = st.file_uploader(
    "Choose your resume",
    type=["pdf", "docx"]
)

st.header("💼 Job Description")

job_description = st.text_area(
    "Paste job description",
    height=220,
    placeholder="Paste the complete job description here..."
)


# --------------------------------
# ANALYZE BUTTON
# --------------------------------

if st.button(
    "🚀 Analyze Resume",
    use_container_width=True
):

    if uploaded_file is None:

        st.warning("Please upload your resume.")

    elif not job_description.strip():

        st.warning("Please enter a job description.")

    else:

        try:

            with st.spinner("Analyzing your resume..."):

                if uploaded_file.name.lower().endswith(".pdf"):

                    resume_text = extract_pdf(uploaded_file)

                else:

                    resume_text = extract_docx(uploaded_file)

                if not resume_text.strip():

                    st.error(
                        "No readable text found. "
                        "Please upload a text-based PDF or DOCX."
                    )

                    st.stop()

                resume_skills = extract_skills(
                    resume_text
                )

                jd_skills = extract_skills(
                    job_description
                )

                matched = [
                    skill for skill in jd_skills
                    if skill in resume_skills
                ]

                missing = [
                    skill for skill in jd_skills
                    if skill not in resume_skills
                ]

                if jd_skills:

                    keyword_score = (
                        len(matched) / len(jd_skills)
                    ) * 100

                else:

                    keyword_score = 0.0

                similarity = calculate_similarity(
                    resume_text,
                    job_description
                )

                sections = analyze_sections(
                    resume_text
                )

                section_score = (
                    sum(sections.values()) / 5
                ) * 100

                ats_score = round(
                    (keyword_score * 0.5)
                    + (similarity * 0.3)
                    + (section_score * 0.2),
                    2
                )

                role_predictions = predict_job_role(
                    resume_text
                )

                recommendations = generate_recommendations(
                    missing,
                    sections,
                    similarity
                )

                st.session_state["results"] = {

                    "similarity": similarity,

                    "keyword_score": round(
                        keyword_score, 2
                    ),

                    "ats_score": ats_score,

                    "matched": matched,

                    "missing": missing,

                    "resume_skills": resume_skills,

                    "sections": sections,

                    "role_predictions": role_predictions,

                    "recommendations": recommendations
                }

        except Exception as e:

            st.error(
                f"An error occurred: {str(e)}"
            )


# --------------------------------
# DISPLAY RESULTS
# --------------------------------

if "results" in st.session_state:

    result = st.session_state["results"]

    st.divider()

    st.header("📊 Resume Analysis Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "ATS Compatibility Estimate",
            f"{result['ats_score']}%"
        )

    with col2:

        st.metric(
            "Keyword Match",
            f"{result['keyword_score']}%"
        )

    with col3:

        st.metric(
            "Text Similarity",
            f"{result['similarity']}%"
        )

    st.subheader("🎯 ATS Compatibility")

    st.progress(
        min(
            max(result["ats_score"] / 100, 0.0),
            1.0
        )
    )

    st.caption(
        "Experimental compatibility estimate, "
        "not a score from a real ATS platform."
    )

    # --------------------------------
    # ML JOB ROLE CLASSIFICATION
    # --------------------------------

    st.divider()

    st.header("🤖 ML Job Role Classification")

    predictions = result["role_predictions"]

    best_prediction = predictions[0]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Job Role",
            best_prediction["role"]
        )

    with col2:

        st.metric(
            "Model Probability",
            f"{best_prediction['probability']}%"
        )

    role_chart_data = pd.DataFrame(predictions)

    fig_roles = px.bar(
        role_chart_data,
        x="probability",
        y="role",
        orientation="h",
        title="Job Role Prediction",
        labels={
            "probability": "Model Probability (%)",
            "role": "Job Role"
        }
    )

    st.plotly_chart(
        fig_roles,
        use_container_width=True
    )

    st.caption(
        "Experimental prediction using a small, "
        "handcrafted demonstration dataset. "
        "Probabilities are not calibrated hiring confidence."
    )

    # --------------------------------
    # KEYWORD ANALYSIS
    # --------------------------------

    st.divider()

    st.header("🔍 Keyword Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("✅ Matched Keywords")

        if result["matched"]:

            for skill in result["matched"]:
                st.success(skill)

        else:

            st.info("No matched keywords found.")

    with col2:

        st.subheader("⚠️ Missing Keywords")

        if result["missing"]:

            for skill in result["missing"]:
                st.warning(skill)

        else:

            st.success("No missing skills detected.")

    # --------------------------------
    # KEYWORD VISUALIZATION
    # --------------------------------

    st.divider()

    st.header("📈 Keyword Match Visualization")

    chart_data = pd.DataFrame({
        "Category": ["Matched", "Missing"],
        "Count": [
            len(result["matched"]),
            len(result["missing"])
        ]
    })

    if chart_data["Count"].sum() > 0:

        fig = px.pie(
            chart_data,
            names="Category",
            values="Count",
            title="Matched vs Missing Skills",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No skills were detected in the job description."
        )

    # --------------------------------
    # SECTION ANALYSIS
    # --------------------------------

    st.divider()

    st.header("📋 Resume Section Analysis")

    section_df = pd.DataFrame({
        "Section": list(result["sections"].keys()),
        "Status": [
            "Present" if value else "Missing"
            for value in result["sections"].values()
        ]
    })

    st.dataframe(
        section_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------
    # SKILLS DETECTED
    # --------------------------------

    st.divider()

    st.header("💡 Skills Detected in Resume")

    if result["resume_skills"]:

        st.write(
            ", ".join(result["resume_skills"])
        )

    else:

        st.info("No skills detected.")

    # --------------------------------
    # ML MODEL COMPARISON
    # --------------------------------

    st.divider()

    st.header("📊 ML Model Performance Comparison")

    st.write(
        "The following metrics are calculated on a held-out "
        "test split of the handcrafted demonstration dataset."
    )

    st.dataframe(
        evaluation_df,
        use_container_width=True,
        hide_index=True
    )

    metric_chart = evaluation_df.melt(
        id_vars="Model",
        value_vars=[
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],
        var_name="Metric",
        value_name="Score"
    )

    fig_comparison = px.bar(
        metric_chart,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="ML Model Comparison"
    )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )

    st.info(
        f"Selected model for prediction: {best_model_name}"
    )

    st.caption(
        "These evaluation results measure performance on a "
        "small synthetic dataset. They do not establish "
        "real-world resume classification accuracy."
    )

    
# --------------------------------
# CONFUSION MATRIX
# --------------------------------

st.header("🔬 Confusion Matrix")

best_test_model = MODEL_FACTORIES[
    best_model_name
]()

best_test_model.fit(
    X_train,
    y_train
)

test_predictions = best_test_model.predict(
    X_test
)

labels = sorted(set(y))

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

fig_cm = px.imshow(
    cm,
    x=labels,
    y=labels,
    text_auto=True,
    color_continuous_scale="Blues",
    labels={
        "x": "Predicted Label",
        "y": "Actual Label",
        "color": "Count"
    },
    title="Confusion Matrix"
)

fig_cm.update_layout(
    xaxis_tickangle=-45
)

st.plotly_chart(
    fig_cm,
    use_container_width=True
)

# --------------------------------
# RECOMMENDATIONS
# --------------------------------

st.divider()

st.header("🚀 Improvement Recommendations")

for recommendation in result["recommendations"]:
    st.write("• " + recommendation)

    # --------------------------------
    # PDF DOWNLOAD
    # --------------------------------

    st.divider()

    st.header("📥 Download Analysis Report")

    pdf_file = generate_pdf_report(
        result
    )

    st.download_button(
        label="Download PDF Report",
        data=pdf_file,
        file_name="AI_Resume_Analysis_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

    st.caption(
        "AI Resume Analyzer | Experimental NLP and ML project"
    )
