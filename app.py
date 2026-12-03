# ============================================================
# MULTILINGUAL CODE-SWITCHING NLP SYSTEM
# Streamlit Interactive Interface
# ============================================================

import re
from collections import Counter

import pandas as pd
import streamlit as st
from deep_translator import GoogleTranslator


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multilingual Code-Switching NLP",
    page_icon="🌐",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main-title {
    font-size: 35px;
    font-weight: bold;
    text-align: center;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    margin-bottom: 25px;
}

.result-box {
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #ddd;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🌐 Multilingual Code-Switching NLP System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Language Identification • Code-Switching • '
    'Transliteration • Sentiment • POS • NER • Translation</div>',
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATASET
# ============================================================

DATASET_PATH = "codeswitching.csv"

try:

    df = pd.read_csv(DATASET_PATH)

    # Automatically detect text column
    if "text" in df.columns:
        text_col = "text"

    elif "sentence" in df.columns:
        text_col = "sentence"

    else:
        text_col = df.columns[0]

except Exception:

    st.warning(
        "codeswitching.csv was not found. Using sample data."
    )

    df = pd.DataFrame({
        "text": [
            "Naan college ku poiten today",
            "எனக்கு English பிடிக்கும்",
            "I am very happy இன்று",
            "நான் இன்று college போனேன்",
            "This is romba நல்லா",
            "நீ எப்படி இருக்கிறாய்",
            "I love தமிழ்",
            "நாளைக்கு college போறேன்"
        ]
    })

    text_col = "text"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove @mentions
    text = re.sub(r"@\w+", "", text)

    # Remove # symbol but keep the word
    text = re.sub(r"#", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    return re.findall(
        r"\w+|[^\w\s]",
        text,
        re.UNICODE
    )


# ============================================================
# LANGUAGE IDENTIFICATION
# ============================================================

def identify_language(token):

    if re.fullmatch(r"[\u0B80-\u0BFF]+", token):
        return "Tamil"

    elif re.fullmatch(r"[A-Za-z]+", token):
        return "English"

    elif re.fullmatch(r"\d+", token):
        return "Number"

    else:
        return "Other"


def language_identification(text):

    tokens = tokenize(text)

    results = []

    for token in tokens:

        results.append({
            "Token": token,
            "Language": identify_language(token)
        })

    return pd.DataFrame(results)


# ============================================================
# CODE-SWITCHING PATTERN
# ============================================================

def switching_pattern(text):

    tokens = tokenize(text)

    languages = []

    for token in tokens:

        lang = identify_language(token)

        if lang == "Tamil":
            languages.append("TA")

        elif lang == "English":
            languages.append("EN")

    if "TA" in languages and "EN" in languages:

        pattern = "Tamil + English"

        code_switched = "Yes"

    elif "TA" in languages:

        pattern = "Tamil Only"

        code_switched = "No"

    elif "EN" in languages:

        pattern = "English Only"

        code_switched = "No"

    else:

        pattern = "Other"

        code_switched = "No"

    return pattern, code_switched


# ============================================================
# ROMAN TAMIL → TAMIL
# ============================================================

roman_tamil = {

    "naan": "நான்",
    "nan": "நான்",
    "nee": "நீ",
    "neenga": "நீங்கள்",

    "enna": "என்ன",
    "epdi": "எப்படி",
    "eppadi": "எப்படி",

    "romba": "ரொம்ப",
    "nalla": "நல்ல",

    "illa": "இல்ல",
    "illai": "இல்லை",

    "venum": "வேண்டும்",
    "vendam": "வேண்டாம்",

    "seri": "சரி",

    "inga": "இங்க",
    "anga": "அங்க",

    "ippo": "இப்போது",
    "innaiku": "இன்று",
    "naalaiku": "நாளைக்கு",

    "saptiya": "சாப்பிட்டியா",
    "sapten": "சாப்பிட்டேன்",

    "panra": "பண்ற",
    "pannen": "பண்ணேன்",

    "poga": "போக",
    "poren": "போறேன்",

    "vandha": "வந்த",
    "varuven": "வருவேன்"
}


def transliterate_roman_tamil(text):

    words = text.split()

    result = []

    for word in words:

        # Keep punctuation separately
        clean_word = re.sub(
            r"[^\w]",
            "",
            word.lower()
        )

        punctuation = word[len(clean_word):]

        if clean_word in roman_tamil:

            translated = roman_tamil[clean_word]

            result.append(
                translated + punctuation
            )

        else:

            result.append(word)

    return " ".join(result)


# ============================================================
# SENTIMENT ANALYSIS
# ============================================================

positive_words = {

    "good",
    "great",
    "happy",
    "love",
    "amazing",
    "nice",
    "excellent",
    "like",
    "best",

    "நல்ல",
    "நல்லா",
    "சந்தோஷம்",
    "பிடிக்கும்",
    "அருமை",
    "மகிழ்ச்சி"
}


negative_words = {

    "bad",
    "sad",
    "hate",
    "angry",
    "worst",
    "poor",
    "terrible",
    "dislike",

    "கெட்ட",
    "சோகம்",
    "பிடிக்கவில்லை",
    "கோபம்",
    "மோசம்"
}


def sentiment_analysis(text):

    tokens = tokenize(text)

    positive_count = 0
    negative_count = 0

    for token in tokens:

        word = token.lower()

        if word in positive_words:
            positive_count += 1

        if word in negative_words:
            negative_count += 1

    if positive_count > negative_count:

        return "Positive"

    elif negative_count > positive_count:

        return "Negative"

    else:

        return "Neutral"


# ============================================================
# POS TAGGING
# ============================================================

pronouns = {
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
    "it"
}


verbs = {
    "am",
    "is",
    "are",
    "was",
    "were",
    "go",
    "going",
    "went",
    "come",
    "came",
    "eat",
    "love",
    "like"
}


adjectives = {
    "good",
    "great",
    "happy",
    "sad",
    "beautiful",
    "amazing",
    "nice"
}


def pos_tagging(text):

    tokens = tokenize(text)

    result = []

    for token in tokens:

        word = token.lower()

        if identify_language(token) == "Tamil":

            tag = "TAMIL_WORD"

        elif word in pronouns:

            tag = "PRONOUN"

        elif word in verbs:

            tag = "VERB"

        elif word in adjectives:

            tag = "ADJECTIVE"

        elif identify_language(token) == "English":

            tag = "NOUN"

        else:

            tag = "OTHER"

        result.append({
            "Word": token,
            "POS": tag
        })

    return pd.DataFrame(result)


# ============================================================
# NAMED ENTITY RECOGNITION
# ============================================================

locations = {
    "chennai",
    "madurai",
    "coimbatore",
    "bangalore",
    "delhi",
    "mumbai"
}


def ner_detection(text):

    tokens = tokenize(text)

    result = []

    for token in tokens:

        if token.lower() in locations:

            entity = "LOCATION"

        elif (
            identify_language(token) == "English"
            and token[0].isupper()
        ):

            entity = "ENTITY"

        else:

            entity = "O"

        result.append({
            "Word": token,
            "NER": entity
        })

    return pd.DataFrame(result)


# ============================================================
# OLD WORD-LEVEL TAMIL → ENGLISH
# ============================================================

tamil_to_english = {

    "நான்": "I",
    "நீ": "you",
    "நீங்கள்": "you",

    "என்ன": "what",
    "எப்படி": "how",

    "ரொம்ப": "very",

    "நல்ல": "good",
    "நல்லா": "good",

    "இல்ல": "no",
    "இல்லை": "no",

    "பிடிக்கும்": "like",
    "பிடிக்கவில்லை": "do not like",

    "இன்று": "today",
    "நேற்று": "yesterday",
    "நாளைக்கு": "tomorrow",

    "கல்லூரி": "college",

    "வந்தான்": "came",

    "போறேன்": "going",
    "போகிறேன்": "going",

    "சாப்பிட்டியா": "did you eat",

    "சந்தோஷம்": "happy",

    "மிகவும்": "very"
}


def word_level_translation(text):

    words = text.split()

    result = []

    for word in words:

        clean_word = re.sub(
            r"[^\w]",
            "",
            word
        )

        if clean_word in tamil_to_english:

            result.append(
                tamil_to_english[clean_word]
            )

        else:

            result.append(word)

    return " ".join(result)


# ============================================================
# IMPROVED FULL-SENTENCE TRANSLATION
# ============================================================

LANGUAGES = {

    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
    "Telugu": "te",
    "Malayalam": "ml",
    "Kannada": "kn",
    "Bengali": "bn",
    "Marathi": "mr",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Urdu": "ur",
    "Arabic": "ar",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Italian": "it",
    "Portuguese": "pt",
    "Russian": "ru",
    "Chinese": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko"
}


# ------------------------------------------------------------
# Roman Tamil normalization before translation
# ------------------------------------------------------------

def normalize_roman_tamil(text):

    words = text.split()

    output = []

    for word in words:

        # Separate punctuation
        match = re.match(
            r"^([A-Za-z]+)([.,!?;:]*)$",
            word
        )

        if match:

            base = match.group(1).lower()
            punctuation = match.group(2)

            if base in roman_tamil:

                output.append(
                    roman_tamil[base] + punctuation
                )

            else:

                output.append(word)

        else:

            output.append(word)

    return " ".join(output)


# ------------------------------------------------------------
# Full sentence translation
# ------------------------------------------------------------

def translate_full_sentence(
    text,
    target_language
):

    try:

        if not text or not text.strip():

            return "Please enter a sentence."

        target_code = LANGUAGES[target_language]

        # Step 1:
        # Convert known Roman Tamil words into Tamil
        normalized_text = normalize_roman_tamil(text)

        # Step 2:
        # Translate the COMPLETE sentence
        translator = GoogleTranslator(
            source="auto",
            target=target_code
        )

        translated = translator.translate(
            normalized_text
        )

        if translated is None or not str(translated).strip():

            return "Translation unavailable."

        return translated

    except Exception as e:

        return (
            "Translation failed. "
            "Please check your internet connection "
            "and try again."
        )


# ============================================================
# ANALYZE COMPLETE TEXT
# ============================================================

def analyze_text(text):

    cleaned = clean_text(text)

    lang_df = language_identification(cleaned)

    pattern, code_switched = switching_pattern(
        cleaned
    )

    transliteration = transliterate_roman_tamil(
        cleaned
    )

    sentiment = sentiment_analysis(
        cleaned
    )

    pos_df = pos_tagging(
        cleaned
    )

    ner_df = ner_detection(
        cleaned
    )

    word_translation = word_level_translation(
        cleaned
    )

    return {

        "cleaned": cleaned,

        "language_df": lang_df,

        "pattern": pattern,

        "code_switched": code_switched,

        "transliteration": transliteration,

        "sentiment": sentiment,

        "pos_df": pos_df,

        "ner_df": ner_df,

        "word_translation": word_translation
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📌 Examples")

examples = [

    "I am very happy இன்று",

    "Naan college ku poiten today",

    "எனக்கு English பிடிக்கும்",

    "நான் இன்று college போனேன்",

    "This is romba நல்லா",

    "நீ எப்படி இருக்கிறாய்"

]

selected_example = st.sidebar.selectbox(
    "Choose an example:",
    ["None"] + examples
)


# ============================================================
# USER INPUT
# ============================================================

if selected_example != "None":

    default_text = selected_example

else:

    default_text = ""


user_text = st.text_area(
    "Enter a code-switched sentence:",
    value=default_text,
    height=120,
    placeholder="Example: I am very happy இன்று"
)


# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze_button = st.button(
    "🔍 Analyze Sentence",
    use_container_width=True
)


if analyze_button:

    if not user_text.strip():

        st.error(
            "Please enter a sentence."
        )

    else:

        result = analyze_text(
            user_text
        )

        # Save result in session
        st.session_state["analysis"] = result
        st.session_state["user_text"] = user_text


# ============================================================
# DISPLAY RESULTS
# ============================================================

if "analysis" in st.session_state:

    result = st.session_state["analysis"]

    current_text = st.session_state["user_text"]


    # ========================================================
    # SUMMARY
    # ========================================================

    st.subheader("📊 Sentence Summary")

    lang_df = result["language_df"]

    tamil_count = len(
        lang_df[
            lang_df["Language"] == "Tamil"
        ]
    )

    english_count = len(
        lang_df[
            lang_df["Language"] == "English"
        ]
    )

    number_count = len(
        lang_df[
            lang_df["Language"] == "Number"
        ]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Tamil Tokens",
        tamil_count
    )

    col2.metric(
        "English Tokens",
        english_count
    )

    col3.metric(
        "Numbers",
        number_count
    )

    col4.metric(
        "Code-Switched",
        result["code_switched"]
    )


    # ========================================================
    # TABS
    # ========================================================

    tabs = st.tabs([

        "🔤 Language ID",

        "🔄 Code-Switching",

        "🔤 Transliteration",

        "😊 Sentiment",

        "🏷️ POS & NER",

        "🌍 Translation"

    ])


    # ========================================================
    # LANGUAGE ID
    # ========================================================

    with tabs[0]:

        st.subheader(
            "Language Identification"
        )

        st.dataframe(
            result["language_df"],
            use_container_width=True
        )


    # ========================================================
    # CODE SWITCHING
    # ========================================================

    with tabs[1]:

        st.subheader(
            "Code-Switching Analysis"
        )

        st.write(
            "**Pattern:**",
            result["pattern"]
        )

        st.write(
            "**Code-Switched:**",
            result["code_switched"]
        )


    # ========================================================
    # TRANSLITERATION
    # ========================================================

    with tabs[2]:

        st.subheader(
            "Roman Tamil → Tamil"
        )

        st.write(
            result["transliteration"]
        )


    # ========================================================
    # SENTIMENT
    # ========================================================

    with tabs[3]:

        st.subheader(
            "Sentiment Analysis"
        )

        sentiment = result["sentiment"]

        if sentiment == "Positive":

            st.success(
                "😊 Positive"
            )

        elif sentiment == "Negative":

            st.error(
                "😞 Negative"
            )

        else:

            st.info(
                "😐 Neutral"
            )


    # ========================================================
    # POS + NER
    # ========================================================

    with tabs[4]:

        st.subheader(
            "POS Tagging"
        )

        st.dataframe(
            result["pos_df"],
            use_container_width=True
        )

        st.subheader(
            "Named Entity Recognition"
        )

        st.dataframe(
            result["ner_df"],
            use_container_width=True
        )


    # ========================================================
    # FULL SENTENCE TRANSLATION
    # ========================================================

    with tabs[5]:

        st.subheader(
            "🌍 Full Sentence Translation"
        )

        st.info(
            "The complete sentence is translated together. "
            "It is NOT translated word-by-word."
        )

        st.write("### Input Sentence")

        st.code(
            current_text,
            language=None
        )


        # ----------------------------------------------------
        # Language selection
        # ----------------------------------------------------

        selected_languages = st.multiselect(

            "Select target languages:",

            list(LANGUAGES.keys()),

            default=[
                "English",
                "Tamil",
                "Hindi",
                "Malayalam"
            ]

        )


        # ----------------------------------------------------
        # Translation button
        # ----------------------------------------------------

        translate_button = st.button(
            "🌐 Translate Full Sentence",
            use_container_width=True
        )


        if translate_button:

            if not selected_languages:

                st.warning(
                    "Please select at least one language."
                )

            else:

                translation_results = []

                progress = st.progress(0)

                total = len(
                    selected_languages
                )

                for index, language in enumerate(
                    selected_languages
                ):

                    translated_text = (
                        translate_full_sentence(
                            current_text,
                            language
                        )
                    )

                    translation_results.append({

                        "Language": language,

                        "Translation":
                            translated_text

                    })

                    progress.progress(
                        (index + 1) / total
                    )


                progress.empty()


                # ------------------------------------------------
                # Display translation table
                # ------------------------------------------------

                translation_df = pd.DataFrame(
                    translation_results
                )

                st.subheader(
                    "Translation Results"
                )

                st.dataframe(
                    translation_df,
                    use_container_width=True,
                    hide_index=True
                )


                # ------------------------------------------------
                # Individual translation cards
                # ------------------------------------------------

                st.subheader(
                    "Translated Sentences"
                )

                for item in translation_results:

                    st.markdown(
                        f"### {item['Language']}"
                    )

                    st.success(
                        item["Translation"]
                    )


        # ----------------------------------------------------
        # Word-level translation kept separately
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "Dictionary-Based Tamil → English"
        )

        st.caption(
            "This is only the old word-level dictionary "
            "translation. The translation above is "
            "full-sentence translation."
        )

        st.write(
            result["word_translation"]
        )


    # ========================================================
    # COMPLETE ANALYSIS TABLE
    # ========================================================

    st.divider()

    st.subheader(
        "📋 Complete NLP Analysis"
    )

    complete_data = {

        "Input":
            current_text,

        "Language Pattern":
            result["pattern"],

        "Code-Switched":
            result["code_switched"],

        "Transliteration":
            result["transliteration"],

        "Sentiment":
            result["sentiment"],

        "Word Translation":
            result["word_translation"]

    }

    complete_df = pd.DataFrame(
        [complete_data]
    )

    st.dataframe(
        complete_df,
        use_container_width=True
    )


    # ========================================================
    # DOWNLOAD ANALYSIS
    # ========================================================

    csv_data = complete_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="⬇️ Download Analysis CSV",

        data=csv_data,

        file_name="code_switching_analysis.csv",

        mime="text/csv"

    )


# ============================================================
# DATASET SECTION
# ============================================================

st.divider()

st.subheader(
    "📁 Dataset"
)

st.write(
    f"Number of records: **{len(df)}**"
)

with st.expander(
    "View Dataset"
):

    st.dataframe(
        df,
        use_container_width=True
    )