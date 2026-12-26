
import streamlit as st
import pandas as pd
import joblib
import re
import requests
import socket
import ipaddress
import sys

from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse, parse_qs, urljoin
from bs4 import BeautifulSoup
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evidence_search import search_evidence


MODELS_DIR = PROJECT_ROOT / "models"

# Check these filenames against your models folder.
MODEL_PATHS = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.pkl",
    "Naive Bayes": MODELS_DIR / "naive_bayes.pkl",
    "Linear SVM": MODELS_DIR / "linear_svm.pkl",
}

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Shynba | Is it really true?",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F8FC;
    color: #20243A;
}

[data-testid="stSidebar"] {
    background-color: #EEF0F8;
}

h1, h2, h3 {
    color: #20243A;
}

.main-title {
    font-size: 48px;
    font-weight: 800;
    color: #29335C;
    margin-bottom: 0;
}

.subtitle {
    font-size: 18px;
    color: #737B96;
    margin-top: 4px;
}

div.stButton > button {
    border-radius: 9px;
    border: none;
    background-color: #4856A6;
    color: white;
    font-weight: 600;
    padding: 10px 18px;
}

div.stButton > button:hover {
    background-color: #354286;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. SESSION STATE
# =========================================================

DEFAULT_STATE = {
    "analyzed_article": "",
    "predictions": None,
    "analysis_text": "",
    "extracted_article": "",
    "extracted_video_transcript": "",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 5. LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    loaded_models = {}
    errors = []

    for name, path in MODEL_PATHS.items():

        if not path.exists():
            errors.append(
                f"{name}: missing file {path.name}"
            )
            continue

        try:
            loaded_models[name] = joblib.load(path)

        except Exception as error:
            errors.append(
                f"{name}: {error}"
            )

    loaded_vectorizer = None

    if VECTORIZER_PATH.exists():

        try:
            loaded_vectorizer = joblib.load(
                VECTORIZER_PATH
            )

        except Exception as error:
            errors.append(
                f"Vectorizer: {error}"
            )

    else:
        errors.append(
            f"Missing vectorizer: {VECTORIZER_PATH.name}"
        )

    return loaded_models, loaded_vectorizer, errors


models, vectorizer, model_errors = load_models()


# =========================================================
# 6. TEXT PREPROCESSING
# =========================================================

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# 7. URL VALIDATION
# =========================================================

def validate_public_url(url):

    try:

        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        if not parsed.hostname:
            return False

        hostname = parsed.hostname.lower()

        if hostname == "localhost":
            return False

        addresses = socket.getaddrinfo(
            hostname,
            None,
            proto=socket.IPPROTO_TCP
        )

        for address in addresses:

            ip = ipaddress.ip_address(
                address[4][0]
            )

            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
            ):
                return False

        return True

    except Exception:
        return False


# =========================================================
# 8. EXTRACT WEBSITE AND PDF CONTENT
# =========================================================

def extract_article_text(url):

    current_url = url

    headers = {
        "User-Agent": "Mozilla/5.0 Shynba/1.0"
    }

    max_size = 5 * 1024 * 1024

    for _ in range(5):

        if not validate_public_url(current_url):
            raise ValueError(
                "This URL is not considered safe to access."
            )

        response = requests.get(
            current_url,
            headers=headers,
            timeout=15,
            stream=True,
            allow_redirects=False
        )

        if response.is_redirect or response.is_permanent_redirect:

            location = response.headers.get("Location")

            response.close()

            if not location:
                raise ValueError("Invalid redirect.")

            current_url = urljoin(
                current_url,
                location
            )

            continue

        if response.status_code != 200:

            response.close()

            raise ValueError(
                f"Website returned status code {response.status_code}."
            )

        content_type = response.headers.get(
            "Content-Type",
            ""
        ).lower()

        content = bytearray()

        for chunk in response.iter_content(8192):

            if chunk:
                content.extend(chunk)

            if len(content) > max_size:

                response.close()

                raise ValueError(
                    "The file exceeds the 5 MB limit."
                )

        response.close()

        is_pdf = (
            "application/pdf" in content_type
            or current_url.lower().split("?")[0].endswith(".pdf")
        )

        if is_pdf:

            reader = PdfReader(
                BytesIO(bytes(content))
            )

            article_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif "text/html" in content_type:

            soup = BeautifulSoup(
                bytes(content),
                "html.parser"
            )

            for element in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "aside"
            ]):
                element.decompose()

            elements = soup.find_all([
                "p",
                "h1",
                "h2",
                "h3",
                "article"
            ])

            article_text = "\n".join(
                element.get_text(" ", strip=True)
                for element in elements
            )

            if not article_text.strip():
                article_text = soup.get_text(
                    " ",
                    strip=True
                )

        else:

            raise ValueError(
                "This link does not appear to contain an HTML article or PDF."
            )

        article_text = article_text.strip()

        if len(article_text) < 200:
            raise ValueError(
                "Not enough readable text could be extracted."
            )

        return article_text[:20000]

    raise ValueError("Too many redirects.")


# =========================================================
# 9. YOUTUBE VIDEO ID
# =========================================================

def get_youtube_video_id(url):

    parsed = urlparse(url)

    hostname = (parsed.hostname or "").lower()

    if hostname == "youtu.be":
        return parsed.path.strip("/")

    if hostname in (
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com"
    ):

        if parsed.path == "/watch":

            return parse_qs(
                parsed.query
            ).get("v", [None])[0]

        if parsed.path.startswith((
            "/embed/",
            "/shorts/"
        )):

            return parsed.path.split("/")[2]

    return None


# =========================================================
# 10. AUTOMATIC YOUTUBE TRANSCRIPT
# =========================================================

def extract_youtube_transcript(url):

    video_id = get_youtube_video_id(url)

    if not video_id:
        raise ValueError(
            "Invalid YouTube URL."
        )

    api = YouTubeTranscriptApi()

    transcript_list = api.list(video_id)

    transcript = None

    try:

        transcript = transcript_list.find_transcript(
            ["en"]
        )

    except Exception:

        try:

            transcript = transcript_list.find_transcript(
                ["ru"]
            ).translate("en")

        except Exception:

            raise ValueError(
                "No suitable English or Russian transcript was found."
            )

    transcript_data = transcript.fetch()

    text_parts = []

    for item in transcript_data:

        if isinstance(item, dict):
            text_parts.append(
                item.get("text", "")
            )

        else:
            text_parts.append(
                getattr(item, "text", "")
            )

    result = " ".join(text_parts)

    if len(result.strip()) < 100:
        raise ValueError(
            "The transcript is too short."
        )

    return result[:20000]


# =========================================================
# 11. SUBTITLE FILE PROCESSING
# =========================================================

def clean_subtitle_text(text):

    # Remove WebVTT header.
    text = re.sub(
        r"^WEBVTT.*",
        "",
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    # Remove subtitle numbering.
    text = re.sub(
        r"^\s*\d+\s*$",
        "",
        text,
        flags=re.MULTILINE
    )

    # Remove timestamps.
    text = re.sub(
        r"\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*"
        r"\d{2}:\d{2}:\d{2}[,.]\d{3}.*",
        "",
        text
    )

    # Remove subtitle formatting tags.
    text = re.sub(
        r"<[^>]+>",
        "",
        text
    )

    # Remove VTT cue settings.
    text = re.sub(
        r"^\s*[A-Za-z]+:[^\n]*$",
        "",
        text,
        flags=re.MULTILINE
    )

    text = re.sub(
        r"\n+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# 12. CLASSIFICATION
# =========================================================

def classify_article(article):

    if not models:
        raise ValueError(
            "No machine learning models could be loaded."
        )

    if vectorizer is None:
        raise ValueError(
            "The TF-IDF vectorizer could not be loaded."
        )

    cleaned_text = preprocess_text(article)

    if not cleaned_text:
        raise ValueError(
            "The article contains no usable text."
        )

    transformed_text = vectorizer.transform([
        cleaned_text
    ])

    predictions = {}

    for model_name, model in models.items():

        prediction = model.predict(
            transformed_text
        )[0]

        predictions[model_name] = int(prediction)

    return predictions


# =========================================================
# 13. LANGUAGE SIGNALS
# =========================================================

def analyze_language_signals(text):

    text_lower = text.lower()

    signals = []

    urgency_words = [
        "urgent",
        "breaking",
        "immediately",
        "shocking",
        "must see",
        "right now",
        "act now"
    ]

    emotional_words = [
        "unbelievable",
        "disaster",
        "miracle",
        "secret",
        "terrifying",
        "incredible"
    ]

    conspiracy_words = [
        "they don't want you to know",
        "hidden truth",
        "mainstream media",
        "cover up"
    ]

    if any(word in text_lower for word in urgency_words):
        signals.append(
            "Urgent or pressure-based language"
        )

    if any(word in text_lower for word in emotional_words):
        signals.append(
            "Strong emotional wording"
        )

    if any(word in text_lower for word in conspiracy_words):
        signals.append(
            "Conspiracy-related expressions"
        )

    if text.count("!") >= 5:
        signals.append(
            "Frequent exclamation marks"
        )

    if text.count("?") >= 8:
        signals.append(
            "Frequent question marks"
        )

    if not signals:
        signals.append(
            "No obvious language signals were detected."
        )

    return signals


# =========================================================
# 14. MODEL PERFORMANCE
# =========================================================

def show_model_performance():

    metrics_path = MODELS_DIR / "model_metrics.csv"

    if not metrics_path.exists():

        st.info(
            "A model_metrics.csv file has not been added yet."
        )

        return

    try:

        metrics = pd.read_csv(metrics_path)

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

    except Exception as error:

        st.error(
            f"Could not read model metrics: {error}"
        )


# =========================================================
# 15. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🔎 Shynba")

    st.caption("Is it really true?")

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "News Analysis",
            "Model Performance",
            "About"
        ]
    )

    st.markdown("---")

    st.caption(
        "Recognize. Analyze. Question."
    )


# =========================================================
# 16. HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        '<p class="main-title">Shynba</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Is it really true?</p>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(
        "## Information deserves to be questioned."
    )

    st.write(
        """
        Shynba helps users examine online information by
        analyzing language patterns and finding external
        sources related to an article or claim.
        """
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🤖 AI analysis")
        st.write(
            "Compare predictions from three machine learning models."
        )

    with col2:
        st.markdown("### 🔎 Evidence search")
        st.write(
            "Find external sources related to a claim."
        )

    with col3:
        st.markdown("### 📄 Multiple formats")
        st.write(
            "Analyze text, website articles, PDFs and YouTube transcripts."
        )

    st.markdown("---")

    st.info(
        "AI predictions are not proof of truth or falsehood. "
        "Always examine original sources and evidence."
    )


# =========================================================
# 17. NEWS ANALYSIS
# =========================================================

elif page == "News Analysis":

    st.title("News Analysis")

    st.write(
        "Submit an article, website link, PDF or YouTube video "
        "to examine its content."
    )

    input_method = st.radio(
        "Choose your input method",
        [
            "Paste text",
            "Website or PDF link",
            "YouTube video"
        ],
        horizontal=True
    )

    article = ""

    # -----------------------------------------------------
    # PASTE TEXT
    # -----------------------------------------------------

    if input_method == "Paste text":

        article = st.text_area(
            "Paste the article",
            height=250,
            placeholder="Paste the article text here..."
        )

    # -----------------------------------------------------
    # WEBSITE OR PDF
    # -----------------------------------------------------

    elif input_method == "Website or PDF":

        article_url = st.text_input(
            "Enter the article or PDF URL",
            placeholder="https://example.com/article"
        )

        if st.button(
            "Extract article",
            use_container_width=True
        ):

            if not article_url.strip():

                st.warning(
                    "Please enter a URL."
                )

            else:

                with st.spinner(
                    "Extracting article content..."
                ):

                    try:

                        extracted = extract_article_text(
                            article_url.strip()
                        )

                        st.session_state.extracted_article = extracted

                        st.success(
                            "Article content extracted successfully."
                        )

                    except Exception as error:

                        st.error(
                            f"Extraction failed: {error}"
                        )

        article = st.session_state.extracted_article

        if article:

            with st.expander("Preview extracted content"):
                st.write(article[:3000])

    # -----------------------------------------------------
    # YOUTUBE
    # -----------------------------------------------------

    elif input_method == "YouTube video":

        video_url = st.text_input(
            "Enter a YouTube video URL",
            placeholder="https://www.youtube.com/watch?v=..."
        )

        if st.button(
            "Extract transcript",
            use_container_width=True
        ):

            if not video_url.strip():

                st.warning(
                    "Please enter a YouTube URL."
                )

            else:

                with st.spinner(
                    "Trying to retrieve transcript..."
                ):

                    try:

                        extracted = extract_youtube_transcript(
                            video_url.strip()
                        )

                        st.session_state.extracted_video_transcript = extracted

                        st.success(
                            "Transcript extracted successfully."
                        )

                    except Exception:

                        st.warning(
                            "Automatic transcript extraction is unavailable. "
                            "You can provide the transcript manually or upload subtitles."
                        )

        st.markdown("#### Alternative: provide a transcript")

        uploaded_subtitles = st.file_uploader(
            "Upload subtitles",
            type=["srt", "vtt"],
            key="youtube_subtitles"
        )

        manual_transcript = st.text_area(
            "Or paste the video transcript here",
            height=200,
            placeholder="Paste the transcript..."
        )

        if uploaded_subtitles is not None:

            try:

                subtitle_text = uploaded_subtitles.read().decode(
                    "utf-8-sig",
                    errors="replace"
                )

                article = clean_subtitle_text(
                    subtitle_text
                )

            except Exception as error:

                st.error(
                    f"Could not read subtitle file: {error}"
                )

        elif manual_transcript.strip():

            article = manual_transcript.strip()

        else:

            article = st.session_state.extracted_video_transcript

        if article:

            with st.expander("Preview transcript"):
                st.write(article[:3000])

    # -----------------------------------------------------
    # ANALYZE
    # -----------------------------------------------------

    st.markdown("---")

    if st.button(
        "Analyze content",
        use_container_width=True
    ):

        if not article.strip():

            st.warning(
                "Please provide content before analyzing."
            )

        else:

            try:

                predictions = classify_article(article)

                st.session_state.analyzed_article = article

                st.session_state.predictions = predictions

                st.session_state.analysis_text = article

                st.success(
                    "Analysis completed."
                )

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )

    # -----------------------------------------------------
    # RESULTS
    # -----------------------------------------------------

    predictions = st.session_state.predictions

    if predictions:

        st.markdown("---")

        st.subheader("Your result")

        fake_count = sum(
            prediction == 0
            for prediction in predictions.values()
        )

        real_count = sum(
            prediction == 1
            for prediction in predictions.values()
        )

        if fake_count == len(predictions):

            st.warning(
                "FAKE — model prediction"
            )

            st.write(
                "All available AI models identified patterns "
                "commonly associated with fake news."
            )

        elif real_count == len(predictions):

            st.success(
                "REAL — model prediction"
            )

            st.write(
                "All available AI models identified patterns "
                "commonly associated with real news."
            )

        else:

            st.warning(
                "Mixed model predictions"
            )

            st.write(
                "The AI models disagree. Further investigation is recommended."
            )

        st.caption(
            "These predictions are not proof. Check the article's "
            "claims against reliable sources before drawing conclusions."
        )

        # Individual predictions

        st.markdown("#### Individual AI predictions")

        columns = st.columns(len(predictions))

        for column, (model_name, prediction) in zip(
            columns,
            predictions.items()
        ):

            with column:

                st.markdown(f"**{model_name}**")

                if prediction == 0:
                    st.error("FAKE")
                else:
                    st.success("REAL")

        # Language signals

        st.markdown("---")

        st.subheader(
            "What caught Shynba's attention?"
        )

        signals = analyze_language_signals(
            st.session_state.analysis_text
        )

        for signal in signals:
            st.write(f"• {signal}")

        st.caption(
            "These are language observations, not proof that an article is false."
        )

        # Next steps

        st.markdown("---")

        st.subheader(
            "What should you do next?"
        )

        st.write(
            """
            - Look for the original source.
            - Compare the claim with independent reporting.
            - Check the publication date and author.
            - Look for supporting evidence.
            - Be cautious when a claim creates strong emotional reactions.
            """
        )

    # =====================================================
    # 18. EXPLORE THE EVIDENCE
    # =====================================================

    st.markdown("---")

    st.subheader("Explore the Evidence")

    st.write(
        "Find external sources related to an article "
        "or a specific claim."
    )

    evidence_input_type = st.radio(
        "What would you like to investigate?",
        [
            "A specific claim",
            "The analyzed article"
        ],
        horizontal=True,
        key="evidence_input_type"
    )

    search_query = ""

    if evidence_input_type == "A specific claim":

        search_query = st.text_area(
            "Enter a claim to investigate",
            placeholder=(
                "Example: Plastic pollution affects marine ecosystems."
            ),
            key="claim_search_input"
        )

    else:

        analyzed_article = st.session_state.analyzed_article

        if analyzed_article:

            st.success(
                "Previously analyzed content is available."
            )

            st.caption(
                "The beginning of the article will be used as a search query. "
                "This is an initial search, not a full fact-check."
            )

            search_query = analyzed_article[:400]

            with st.expander("Preview search text"):
                st.write(search_query)

        else:

            st.info(
                "Analyze an article first, or select "
                "'A specific claim' to search directly."
            )

    if st.button(
        "Search for Evidence",
        use_container_width=True,
        key="evidence_search_button"
    ):

        if not search_query.strip():

            st.warning(
                "Please provide content to investigate."
            )

        else:

            with st.spinner(
                "Searching for relevant sources..."
            ):

                try:

                    results = search_evidence(
                        search_query,
                        max_results=5
                    )

                    if results:

                        st.success(
                            f"Found {len(results)} relevant sources."
                        )

                        for result in results:

                            with st.container(border=True):

                                st.markdown(
                                    f"**{result.get('title', 'Untitled source')}**"
                                )

                                st.write(
                                    result.get(
                                        "content",
                                        "No description available."
                                    )
                                )

                                source_url = result.get("url")

                                if source_url:

                                    st.caption(source_url)

                                    st.link_button(
                                        "Open source",
                                        source_url
                                    )

                    else:

                        st.info(
                            "No relevant sources were found."
                        )

                except Exception as error:

                    st.error(
                        f"Evidence search failed: {error}"
                    )

    st.caption(
        "Search results provide additional sources to examine. "
        "Their relevance and reliability must be evaluated independently."
    )


# =========================================================
# 19. MODEL PERFORMANCE PAGE
# =========================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Shynba uses three machine learning models "
        "to examine patterns in news text."
    )

    st.markdown("---")

    st.subheader("Models used")

    for model_name in MODEL_PATHS:

        if model_name in models:
            st.success(
                f"{model_name} — loaded"
            )
        else:
            st.error(
                f"{model_name} — not loaded"
            )

    st.markdown("---")

    st.subheader("Evaluation results")

    show_model_performance()

    st.markdown("---")

    st.info(
        "Model performance describes how models performed "
        "on an evaluation dataset. It does not guarantee "
        "that their predictions about a new article are correct."
    )


# =========================================================
# 20. ABOUT PAGE
# =========================================================

elif page == "About":

    st.title("About Shynba")

    st.markdown(
        """
        ## Is it really true?

        Shynba is a project designed to help people examine
        online information more carefully.

        Its name is inspired by the Kazakh phrase
        **«Шын ба?»**, which expresses the question:
        **"Is it really true?"**

        ### How it works

        **1. Text analysis**

        The application processes submitted text and
        transforms it into numerical features using TF-IDF.

        **2. Machine learning**

        Three models analyze the text:

        - Logistic Regression
        - Naive Bayes
        - Linear SVM

        **3. Language signals**

        Shynba identifies selected language patterns
        that may deserve closer attention.

        **4. Evidence search**

        The application can search for external sources
        related to an article or a specific claim.

        ### Important limitations

        Shynba does not independently establish whether
        information is true or false.

        Machine learning models recognize patterns learned
        from their training data. Language signals are only
        indicators, and search results require independent
        evaluation.

        Always check original sources and supporting evidence.
        """
    )


# =========================================================
# 21. MODEL LOADING INFORMATION
# =========================================================

if model_errors:

    with st.sidebar:

        with st.expander("Model loading information"):

            for error in model_errors:
                st.warning(error)
