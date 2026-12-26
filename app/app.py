
import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Shynba | Is it really true?",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #FFFDF8;
    color: #432A25;
}

/* Main content layout */
.block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Headings */
h1, h2, h3 {
    color: #432A25 !important;
    font-weight: 700 !important;
}

h1 {
    letter-spacing: -1px;
}

/* Regular text */
p, label, span {
    color: #432A25;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #F1E8DF;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] p {
    color: #432A25 !important;
}

/* Buttons */
.stButton > button {
    background-color: #8B302D;
    color: white !important;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    padding: 0.55rem 1.2rem;
    transition: background-color 0.2s ease;
}

.stButton > button:hover {
    background-color: #6F2422;
    color: white !important;
    border: none;
}

/* Text area */
.stTextArea textarea {
    background-color: #FFFFFF;
    color: #432A25;
    border: 1px solid #D8C5B5;
    border-radius: 9px;
}

.stTextArea textarea:focus {
    border-color: #8B302D;
    box-shadow: 0 0 0 1px #8B302D;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #F1E8DF;
    border: 1px solid #D8C5B5;
    border-radius: 12px;
    padding: 18px;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #FFFDF8;
    border: 1px solid #D8C5B5;
    border-radius: 10px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #D8C5B5;
    border-radius: 10px;
}

/* Horizontal dividers */
hr {
    border-color: #D8C5B5;
}

/* Footer */
.shynba-footer {
    text-align: center;
    color: #80665B;
    font-size: 0.85rem;
    padding: 1.5rem 0;
}

/* Brand accent */
.brand-accent {
    color: #8B302D;
    font-weight: 700;
    letter-spacing: 2px;
    font-size: 0.8rem;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

METRICS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "model_metrics.csv"
)


# =========================================================
# 4. LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    models = {
        "Logistic Regression": joblib.load(
            MODEL_DIR / "logistic_regression.pkl"
        ),

        "Naive Bayes": joblib.load(
            MODEL_DIR / "naive_bayes.pkl"
        ),

        "Linear SVM": joblib.load(
            MODEL_DIR / "linear_svm.pkl"
        )
    }

    return models


@st.cache_resource
def load_vectorizer():

    return joblib.load(
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )


@st.cache_data
def load_metrics():

    if not METRICS_PATH.exists():
        return None

    return pd.read_csv(METRICS_PATH)


# =========================================================
# 5. TEXT PREPROCESSING
# =========================================================

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text
    )

    # Remove HTML tags
    text = re.sub(
        r"<.*?>",
        "",
        text
    )

    # Normalize unnecessary spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =========================================================
# 6. LOAD PROJECT COMPONENTS
# =========================================================

try:

    models = load_models()
    vectorizer = load_vectorizer()
    metrics_df = load_metrics()

except Exception as error:

    st.error(
        "The project files could not be loaded."
    )

    st.caption(
        "Please check the model files and project structure."
    )

    st.code(str(error))

    st.stop()


# =========================================================
# 7. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    '<p class="brand-accent">NEWS INTELLIGENCE</p>',
    unsafe_allow_html=True
)

st.sidebar.title("🔎 Shynba")

st.sidebar.caption(
    "Is it really true?"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Explore",
    [
        "Home",
        "News Analysis",
        "Model Performance",
        "About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Erkennen. Analysieren. Hinterfragen."
)


# =========================================================
# 8. HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        '<p class="brand-accent">WELCOME TO SHYNBA</p>',
        unsafe_allow_html=True
    )

    st.title("Is it really true?")

    st.subheader(
        "Explore the patterns behind news classifications."
    )

    st.markdown("""
    Shynba is an AI-powered news analysis project
    that explores how machine learning models classify
    English-language news articles.

    By combining natural language processing and
    machine learning, the project demonstrates how
    algorithms can identify statistical patterns in text.
    """)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Machine Learning Models",
            "3"
        )

    with col2:

        st.metric(
            "Analysis Method",
            "NLP"
        )

    with col3:

        st.metric(
            "Input Language",
            "English"
        )

    st.markdown("---")

    st.subheader("How Shynba works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 01")

        st.markdown("**Input**")

        st.write(
            "Provide an English-language news article."
        )

    with col2:

        st.markdown("### 02")

        st.markdown("**Analysis**")

        st.write(
            "Three machine learning models analyze "
            "the text using TF-IDF features."
        )

    with col3:

        st.markdown("### 03")

        st.markdown("**Comparison**")

        st.write(
            "Compare predictions and examine "
            "where the models agree or disagree."
        )

    st.markdown("---")

    st.info(
        "Shynba identifies patterns learned from a dataset. "
        "It does not independently establish whether a news "
        "article is true or false."
    )


# =========================================================
# 9. NEWS ANALYSIS PAGE
# =========================================================

elif page == "News Analysis":

    st.markdown(
        '<p class="brand-accent">TEXT CLASSIFICATION</p>',
        unsafe_allow_html=True
    )

    st.title("News Analysis")

    st.write(
        "Explore how three machine learning models "
        "classify the same news article."
    )

    article = st.text_area(
        "Enter your article:",
        height=250,
        placeholder="Paste your English-language news article here..."
    )

    if st.button("Compare All Models", use_container_width=True):

        if not article.strip():

            st.warning(
                "Please enter an article before starting the analysis."
            )

        else:

            # Clean the article
            cleaned_article = clean_text(article)

            # Convert text into TF-IDF features
            article_vector = vectorizer.transform(
                [cleaned_article]
            )

            st.markdown("---")

            st.subheader("Classification Results")

            predictions = {}

            # Run all three models
            for model_name, model in models.items():

                prediction = model.predict(
                    article_vector
                )[0]

                predictions[model_name] = prediction

            # Display results
            col1, col2, col3 = st.columns(3)

            columns = [col1, col2, col3]

            for column, (model_name, prediction) in zip(
                columns,
                predictions.items()
            ):

                with column:

                    st.markdown(
                        f"**{model_name}**"
                    )

                    if prediction == 0:

                        st.error("FAKE")

                    else:

                        st.success("REAL")

            # -------------------------------------------------
            # AGREEMENT ANALYSIS
            # -------------------------------------------------

            st.markdown("---")

            st.subheader("Model Agreement")

            fake_count = sum(
                prediction == 0
                for prediction in predictions.values()
            )

            real_count = sum(
                prediction == 1
                for prediction in predictions.values()
            )

            if fake_count == 3:

                st.warning(
                    "All three models classified the article "
                    "as FAKE."
                )

            elif real_count == 3:

                st.success(
                    "All three models classified the article "
                    "as REAL."
                )

            else:

                st.info(
                    "The models disagree about this article."
                )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "FAKE predictions",
                    f"{fake_count}/3"
                )

            with col2:

                st.metric(
                    "REAL predictions",
                    f"{real_count}/3"
                )

            st.caption(
                "Agreement means that the models produced "
                "the same classification. It does not mean "
                "that the classification is factually correct."
            )

            # -------------------------------------------------
            # UNDERSTANDING THE PREDICTION
            # -------------------------------------------------

            st.markdown("---")

            st.subheader(
                "Understanding the Prediction"
            )

            st.write("""
            Why did the AI classify this article as fake or real?

            The models were trained on a dataset containing
            articles labeled as fake or real. During training,
            they learned statistical patterns in the text that
            were associated with those labels.
            """)

            with st.expander(
                "1. The model learns language patterns"
            ):

                st.write("""
                The models analyze numerical representations
                of words and word combinations.

                They learn which patterns appeared more often
                in each category in the training dataset.

                These patterns can influence the final prediction,
                but they are not proof that a statement is true
                or false.
                """)

            with st.expander(
                "2. A prediction is not fact verification"
            ):

                st.write("""
                Shynba does not independently check:

                - Whether the author is trustworthy.
                - Whether the information is supported by evidence.
                - Whether the cited sources actually exist.
                - Whether the article is up to date.
                - Whether statements are taken out of context.

                Therefore, a classification cannot replace
                independent fact-checking.
                """)

            with st.expander(
                "3. Why can the model make mistakes?"
            ):

                st.write("""
                Machine learning models can make incorrect
                predictions for several reasons:

                - The training dataset may contain labeling errors.
                - The training data may not represent all news sources.
                - The model may learn misleading text patterns.
                - A genuine article may use language associated
                  with fake-news examples.
                - A misleading article may resemble real-news
                  examples used during training.

                All three models can also share limitations
                because they were trained using the same dataset.
                """)

            with st.expander(
                "4. How should you verify an article?"
            ):

                st.write("""
                Before trusting an article, consider these steps:

                1. Find the original publisher.
                2. Check whether other independent sources
                   report the same information.
                3. Look for evidence, dates, and original sources.
                4. Check whether quotes or images are presented
                   in their original context.
                5. Distinguish facts from opinions and advertising.
                """)

            st.info(
                "Important: Shynba is a machine learning "
                "classification tool, not an independent "
                "fact-checking service. Its predictions should "
                "be treated as indicators, not conclusions."
            )


# =========================================================
# 10. MODEL PERFORMANCE PAGE
# =========================================================

elif page == "Model Performance":

    st.markdown(
        '<p class="brand-accent">MODEL EVALUATION</p>',
        unsafe_allow_html=True
    )

    st.title("Model Performance")

    st.write(
        "Compare the performance of the three trained "
        "machine learning models."
    )

    if metrics_df is None or metrics_df.empty:

        st.warning(
            "Model metrics were not found. "
            "Please run src/evaluate.py first."
        )

    else:

        required_columns = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ]

        if not all(
            column in metrics_df.columns
            for column in required_columns
        ):

            st.error(
                "The metrics file does not contain "
                "all required columns."
            )

        else:

            # Find the model with the highest F1-score
            best_model = metrics_df.loc[
                metrics_df["F1-score"].idxmax()
            ]

            st.markdown("---")

            st.subheader("Best Performing Model")

            st.write(
                f"**{best_model['Model']}**"
            )

            # Display metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:

                st.metric(
                    "Accuracy",
                    f"{best_model['Accuracy']:.2%}"
                )

            with col2:

                st.metric(
                    "Precision",
                    f"{best_model['Precision']:.2%}"
                )

            with col3:

                st.metric(
                    "Recall",
                    f"{best_model['Recall']:.2%}"
                )

            with col4:

                st.metric(
                    "F1-score",
                    f"{best_model['F1-score']:.2%}"
                )

            st.markdown("---")

            st.subheader("Complete Model Comparison")

            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True
            )

            # -------------------------------------------------
            # INTERACTIVE CHART
            # -------------------------------------------------

            st.markdown("---")

            st.subheader("Performance Visualization")

            selected_metric = st.selectbox(
                "Choose a metric:",
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-score"
                ]
            )

            chart_data = metrics_df.set_index(
                "Model"
            )[[selected_metric]]

            st.bar_chart(
                chart_data,
                use_container_width=True
            )

            st.caption(
                "Performance metrics describe results on the "
                "test dataset. They do not guarantee correct "
                "predictions on new articles."
            )


# =========================================================
# 11. ABOUT PAGE
# =========================================================

elif page == "About":

    st.markdown(
        '<p class="brand-accent">ABOUT THE PROJECT</p>',
        unsafe_allow_html=True
    )

    st.title("About Shynba")

    st.subheader(
        "Erkennen. Analysieren. Hinterfragen."
    )

    st.write("""
    Shynba is a machine learning project focused on
    English-language news classification.

    It demonstrates how natural language processing
    can be applied to text analysis and how different
    machine learning algorithms can produce different
    predictions.
    """)

    st.markdown("---")

    st.subheader("Technologies")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - TF-IDF Vectorization
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

    st.markdown("---")

    st.subheader("Machine Learning Models")

    st.markdown("""
    **Logistic Regression**

    A classification algorithm that estimates the
    relationship between text features and categories.

    **Multinomial Naive Bayes**

    A probabilistic algorithm commonly used for
    text classification.

    **Linear Support Vector Machine**

    An algorithm that separates categories by finding
    a decision boundary in the feature space.
    """)

    st.markdown("---")

    st.subheader("Project Limitations")

    st.write("""
    The system learns from a specific labeled dataset.
    Its predictions may be affected by dataset bias,
    labeling errors, and patterns that do not generalize
    to new sources.

    Shynba does not independently verify claims,
    investigate sources, or establish factual accuracy.
    """)

    st.markdown("---")

    st.subheader("Project Philosophy")

    st.write("""
    Technology can support critical thinking, but it
    should not replace it.

    Shynba encourages users to examine information,
    question automated classifications, and verify
    claims through independent sources.
    """)


# =========================================================
# 12. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div class="shynba-footer">
        <strong>SHYNBA</strong><br>
        Is it really true?
    </div>
    """,
    unsafe_allow_html=True
)