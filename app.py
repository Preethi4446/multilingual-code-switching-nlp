"""Multilingual (Tamil-English) code-switching NLP app.

Run with:  streamlit run app.py
The analysis is rule/lexicon based. Translation uses NLLB-200 on this computer (internet only for first download).
"""

import re

import pandas as pd
import streamlit as st


DATASET_PATH = "codeswitching.csv"
MAX_TRANSLATE_CHARS = 5000
MODEL_NAME = "facebook/nllb-200-distilled-600M"

SAMPLES = [
    "I am very happy இன்று",
    "Naan college ku poiten today",
    "எனக்கு English பிடிக்கும்",
    "நான் இன்று college போனேன்",
    "This is romba நல்லா",
    "நீ எப்படி இருக்கிறாய்",
    "I love தமிழ்",
    "நாளைக்கு college போறேன்",
]

LANGUAGES = {
    "English": "eng_Latn", "Tamil": "tam_Taml", "Hindi": "hin_Deva",
    "Telugu": "tel_Telu", "Malayalam": "mal_Mlym", "Kannada": "kan_Knda",
    "Bengali": "ben_Beng", "Marathi": "mar_Deva", "Gujarati": "guj_Gujr",
    "Punjabi": "pan_Guru", "Urdu": "urd_Arab", "Arabic": "arb_Arab",
    "French": "fra_Latn", "German": "deu_Latn", "Spanish": "spa_Latn",
    "Italian": "ita_Latn", "Portuguese": "por_Latn", "Russian": "rus_Cyrl",
    "Chinese": "zho_Hans", "Japanese": "jpn_Jpan", "Korean": "kor_Hang",
}

# ---------------------------------------------------------------- lexicons

ROMAN_TAMIL = {
    "naan": "நான்", "nan": "நான்", "nee": "நீ", "neenga": "நீங்கள்",
    "enakku": "எனக்கு", "unakku": "உனக்கு", "avan": "அவன்", "aval": "அவள்",
    "enna": "என்ன", "epdi": "எப்படி", "eppadi": "எப்படி",
    "romba": "ரொம்ப", "nalla": "நல்ல", "illa": "இல்ல", "illai": "இல்லை",
    "venum": "வேண்டும்", "vendam": "வேண்டாம்", "seri": "சரி",
    "inga": "இங்க", "anga": "அங்க", "ippo": "இப்போது",
    "innaiku": "இன்று", "innaikku": "இன்று",
    "naalaiku": "நாளைக்கு", "nethu": "நேற்று",
    "saptiya": "சாப்பிட்டியா", "sapten": "சாப்பிட்டேன்",
    "panra": "பண்ற", "pannen": "பண்ணேன்",
    "poga": "போக", "poren": "போறேன்", "poiten": "போயிட்டேன்",
    "vandha": "வந்த", "varuven": "வருவேன்",
    "ku": "க்கு", "iruku": "இருக்கு", "irukku": "இருக்கு",
    "pidikum": "பிடிக்கும்", "pidikkum": "பிடிக்கும்", "super": "சூப்பர்",
}
# Words that are also everyday English stay tagged as English
AMBIGUOUS = {"super"}

POSITIVE = {
    "good", "great", "happy", "love", "amazing", "nice", "excellent", "like",
    "best", "awesome", "super", "நல்ல", "நல்லா", "சந்தோஷம்", "பிடிக்கும்",
    "அருமை", "மகிழ்ச்சி", "சூப்பர்",
}
NEGATIVE = {
    "bad", "sad", "hate", "angry", "worst", "poor", "terrible", "dislike",
    "boring", "கெட்ட", "சோகம்", "பிடிக்கவில்லை", "பிடிக்காது", "கோபம்", "மோசம்",
}
NEGATORS_BEFORE = {"not", "no", "never", "don't", "dont", "isn't", "didn't"}
NEGATORS_AFTER = {"இல்லை", "இல்ல"}

POS_LEXICON = {
    "PRON": "i you he she we they it this that நான் நீ நீங்கள் அவன் அவள் "
            "எனக்கு உனக்கு",
    "VERB": "am is are was were go going went come came eat love like hate "
            "போனேன் போறேன் போகிறேன் போயிட்டேன் வந்தான் வருவேன் சாப்பிட்டேன் "
            "சாப்பிட்டியா இருக்கிறாய் இருக்கு பிடிக்கும் பண்ற பண்ணேன்",
    "ADJ": "good great happy sad beautiful amazing nice bad best worst "
           "நல்ல",
    "ADV": "very today tomorrow yesterday now here there ரொம்ப நல்லா இன்று "
           "நேற்று நாளைக்கு இப்போது எப்படி இங்க அங்க",
    "DET": "a an the",
    "ADP": "to in on at of for from with க்கு",
    "CCONJ": "and or but",
}
POS = {word: tag for tag, words in POS_LEXICON.items() for word in words.split()}

LOCATIONS = {
    "chennai", "madurai", "coimbatore", "bangalore", "bengaluru", "delhi",
    "mumbai", "kochi", "trichy", "salem", "india",
    "சென்னை", "மதுரை", "கோயம்புத்தூர்",
}
NOT_ENTITIES = {
    "i", "this", "that", "the", "a", "an", "he", "she", "we", "they", "it",
    "you", "my", "is", "are", "what", "how", "why", "when", "where", "today",
    "tomorrow", "yesterday", "english", "tamil", "good", "very", "super",
    "hello", "hi", "yes", "no", "not",
}

TAMIL_ENGLISH = {
    "நான்": "I", "நீ": "you", "நீங்கள்": "you", "எனக்கு": "to me",
    "என்ன": "what", "எப்படி": "how", "ரொம்ப": "very", "மிகவும்": "very",
    "நல்ல": "good", "நல்லா": "good", "இல்ல": "no", "இல்லை": "no",
    "பிடிக்கும்": "like", "பிடிக்கவில்லை": "do not like", "இன்று": "today",
    "நேற்று": "yesterday", "நாளைக்கு": "tomorrow", "கல்லூரி": "college",
    "வந்தான்": "came", "போனேன்": "went", "போறேன்": "going",
    "போகிறேன்": "going", "போயிட்டேன்": "went", "சாப்பிட்டியா": "did you eat",
    "சந்தோஷம்": "happiness", "தமிழ்": "Tamil",
}

# ---------------------------------------------------------------- core NLP

PUNCT = r"""!-/:-@\[-`{-~।…“”‘’"""
TOKEN_RE = re.compile(
    r"[\u0B80-\u0BFF\u200C\u200D]+"      # Tamil, including vowel signs
    r"|[A-Za-z]+(?:['’][A-Za-z]+)*"      # Latin words and contractions
    r"|\d+(?:[.,]\d+)*"                  # numbers
    rf"|[{PUNCT}]"                       # punctuation
    rf"|[^\s{PUNCT}A-Za-z0-9\u0B80-\u0BFF]+"  # other scripts, emoji
)


def clean_text(text):
    text = re.sub(r"(?:https?://|www\.)\S+", "", str(text))
    text = re.sub(r"(?<!\w)@\w+", "", text)  # mentions, not e-mail addresses
    text = text.replace("#", "")
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return TOKEN_RE.findall(text)


def identify_language(token):
    if re.search(r"[\u0B80-\u0BFF]", token):
        return "Tamil"
    if re.fullmatch(r"[A-Za-z]+(?:['’][A-Za-z]+)*", token):
        word = token.lower()
        if word in ROMAN_TAMIL and word not in AMBIGUOUS:
            return "Tamil (Roman)"
        return "English"
    if re.fullmatch(r"\d+(?:[.,]\d+)*", token):
        return "Number"
    return "Other"


def transliterate(text):
    """Replace known romanised Tamil words, leaving everything else untouched."""
    def swap(match):
        word = match.group(0)
        key = word.lower()
        return word if key in AMBIGUOUS else ROMAN_TAMIL.get(key, word)

    return re.sub(r"[A-Za-z]+(?:['’][A-Za-z]+)*", swap, text)


def switching(tokens):
    sequence = []
    for token in tokens:
        language = identify_language(token)
        if language.startswith("Tamil"):
            sequence.append("TA")
        elif language == "English":
            sequence.append("EN")
    switches = sum(a != b for a, b in zip(sequence, sequence[1:]))
    found = set(sequence)
    if found == {"TA", "EN"}:
        pattern = "Tamil + English"
    elif found == {"TA"}:
        pattern = "Tamil Only"
    elif found == {"EN"}:
        pattern = "English Only"
    else:
        pattern = "Other"
    return {
        "pattern": pattern,
        "code_switched": "Yes" if len(found) == 2 else "No",
        "switch_points": switches,
        "sequence": " → ".join(sequence),
    }


def normalise_word(token):
    word = token.lower().replace("’", "'")
    return word if word in AMBIGUOUS else ROMAN_TAMIL.get(word, word)


def sentiment(tokens):
    words = [normalise_word(t) for t in tokens]
    score, matched = 0, []
    for i, word in enumerate(words):
        value = 1 if word in POSITIVE else -1 if word in NEGATIVE else 0
        if not value:
            continue
        before = words[max(0, i - 2):i]
        after = words[i + 1:i + 2]
        if NEGATORS_BEFORE.intersection(before) or NEGATORS_AFTER.intersection(after):
            value = -value
        score += value
        matched.append(f"{tokens[i]} ({value:+d})")
    label = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
    return label, score, matched


def pos_tag(token):
    if re.fullmatch(rf"[{PUNCT}]", token):
        return "PUNCT"
    language = identify_language(token)
    if language == "Number":
        return "NUM"
    word = normalise_word(token)
    if word in POS:
        return POS[word]
    if language == "English":
        return "NOUN"  # fallback guess
    return "X"


def ner_tag(token, position):
    if token.lower() in LOCATIONS:
        return "LOCATION"
    # A capitalised word that does not start the text is a likely name
    if (position > 0 and token[0].isupper() and token.lower() not in NOT_ENTITIES
            and identify_language(token) == "English"):
        return "ENTITY (guess)"
    return "O"


def analyze(text):
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    table = pd.DataFrame(
        [
            {"Token": t, "Language": identify_language(t),
             "POS": pos_tag(t), "NER": ner_tag(t, i)}
            for i, t in enumerate(tokens)
        ],
        columns=["Token", "Language", "POS", "NER"],
    )
    label, score, matched = sentiment(tokens)
    gloss = " ".join(TAMIL_ENGLISH.get(normalise_word(t), t) for t in tokens)
    return {
        "input": text,
        "cleaned": cleaned,
        "tokens": table,
        "transliteration": transliterate(cleaned),
        "sentiment": label,
        "score": score,
        "matched": matched,
        "gloss": re.sub(r"\s+([.,!?;:])", r"\1", gloss),
        **switching(tokens),
    }


def summary_row(result):
    return {
        "Input": result["input"],
        "Language Pattern": result["pattern"],
        "Code-Switched": result["code_switched"],
        "Switch Points": result["switch_points"],
        "Transliteration": result["transliteration"],
        "Sentiment": result["sentiment"],
        "Word Gloss": result["gloss"],
    }


def to_csv(frame):
    # utf-8-sig so Excel shows Tamil correctly; neutralise formula-like cells
    safe = frame.map(
        lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
    ) if hasattr(frame, "map") else frame.applymap(
        lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
    )
    return safe.to_csv(index=False).encode("utf-8-sig")


# ---------------------------------------------------------------- services

@st.cache_resource(show_spinner=False)
def load_model():
    # Imported here so the rest of the app opens quickly
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


@st.cache_data(show_spinner=False)
def translate(text, target):
    has_tamil = bool(re.search(r"[\u0B80-\u0BFF]", text))
    source = "tam_Taml" if has_tamil else "eng_Latn"
    if source == target:
        if not has_tamil or not re.search(r"[A-Za-z]", text):
            return text  # already entirely in the target language
        source = "eng_Latn"  # mixed sentence going into Tamil
    tokenizer, model = load_model()
    tokenizer.src_lang = source
    # NLLB works best one sentence at a time
    outputs = []
    for sentence in re.split(r"(?<=[.!?।])\s+", text):
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True,
                           max_length=512)
        tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target),
            num_beams=4,
            max_length=512,
        )
        outputs.append(tokenizer.batch_decode(tokens, skip_special_tokens=True)[0])
    return " ".join(outputs)


@st.cache_data
def read_csv(source):
    return pd.read_csv(source)


def load_dataset(upload):
    try:
        if upload is not None:
            upload.seek(0)
        frame = read_csv(upload if upload is not None else DATASET_PATH)
        if not frame.empty:
            return frame, None
        message = "The CSV has no rows. Showing sample data."
    except FileNotFoundError:
        message = f"{DATASET_PATH} not found. Showing sample data."
    except Exception as error:
        message = f"Could not read the CSV ({error}). Showing sample data."
    return pd.DataFrame({"text": SAMPLES}), message


# ---------------------------------------------------------------- interface

def use_example():
    if st.session_state.example != "None":
        st.session_state.user_text = st.session_state.example


def show_analysis(result):
    table = result["tokens"]
    counts = table["Language"].value_counts()
    columns = st.columns(5)
    columns[0].metric("Tamil tokens", int(counts.get("Tamil", 0) + counts.get("Tamil (Roman)", 0)))
    columns[1].metric("English tokens", int(counts.get("English", 0)))
    columns[2].metric("Switch points", result["switch_points"])
    columns[3].metric("Code-switched", result["code_switched"])
    columns[4].metric("Sentiment", result["sentiment"])

    tabs = st.tabs(["Language ID", "Code-Switching", "Transliteration",
                    "Sentiment", "POS & NER", "Translation"])

    with tabs[0]:
        st.dataframe(table[["Token", "Language"]], hide_index=True)
        if not table.empty:
            st.bar_chart(counts)

    with tabs[1]:
        st.write("**Pattern:**", result["pattern"])
        st.write("**Sequence:**", result["sequence"] or "No Tamil or English words")

    with tabs[2]:
        st.write(result["transliteration"])
        st.caption("Only words in the built-in dictionary are converted.")

    with tabs[3]:
        box = {"Positive": st.success, "Negative": st.error}.get(result["sentiment"], st.info)
        box(f"{result['sentiment']} (score {result['score']:+d})")
        st.write("**Matched words:**", ", ".join(result["matched"]) or "None")

    with tabs[4]:
        st.dataframe(table[["Token", "POS", "NER"]], hide_index=True)
        st.caption("Lexicon and rule based. Unknown English words default to NOUN.")

    with tabs[5]:
        show_translation(result)

    report = pd.DataFrame([summary_row(result)])
    st.download_button("⬇️ Download analysis CSV", to_csv(report),
                       "code_switching_analysis.csv", "text/csv")


def show_translation(result):
    chosen = st.multiselect("Target languages", list(LANGUAGES),
                            default=["English", "Tamil", "Hindi", "Malayalam"])
    st.caption("Translated on this computer with NLLB-200. The first run downloads "
               "the model and can take a long time.")
    if st.button("🌐 Translate full sentence"):
        st.session_state.pop("translations", None)
        source = result["transliteration"]
        if not chosen:
            st.warning("Select at least one language.")
        elif not source:
            st.warning("Nothing to translate after cleaning.")
        else:
            try:
                with st.spinner("Loading model and translating..."):
                    st.session_state.translations = [
                        {"Language": language,
                         "Translation": translate(source, LANGUAGES[language])}
                        for language in chosen
                    ]
            except Exception as error:
                st.error(f"Translation failed: {type(error).__name__}: {error}")

    if st.session_state.get("translations"):
        frame = pd.DataFrame(st.session_state.translations)
        st.dataframe(frame, hide_index=True)
        st.download_button("⬇️ Download translations", to_csv(frame),
                           "translations.csv", "text/csv")

    st.divider()
    st.write("**Word-by-word dictionary gloss (offline):**", result["gloss"])


def show_dataset():
    upload = st.file_uploader("Upload a CSV (optional)", type="csv")
    frame, message = load_dataset(upload)
    if message:
        st.info(message)
    st.write(f"Records: **{len(frame)}**")
    st.dataframe(frame)

    names = list(frame.columns)
    default = next((names.index(n) for n in ("text", "sentence") if n in names), 0)
    column = st.selectbox("Text column", names, index=default)

    if st.button("Analyze whole dataset"):
        texts = frame[column].dropna().astype(str)
        results = pd.DataFrame([summary_row(analyze(t)) for t in texts])
        if results.empty:
            st.warning("That column has no text.")
            return
        mixed = (results["Code-Switched"] == "Yes").mean()
        st.metric("Code-switched sentences", f"{mixed:.0%}")
        st.bar_chart(results["Sentiment"].value_counts())
        st.dataframe(results, hide_index=True)
        st.download_button("⬇️ Download results", to_csv(results),
                           "batch_analysis.csv", "text/csv")


def main():
    st.set_page_config(page_title="Code-Switching NLP", page_icon="🌐", layout="wide")
    st.title("🌐 Multilingual Code-Switching NLP System")
    st.caption("Language ID • Code-Switching • Transliteration • Sentiment • "
               "POS • NER • Translation")

    st.sidebar.title("📌 Examples")
    st.sidebar.selectbox("Choose an example", ["None"] + SAMPLES,
                         key="example", on_change=use_example)

    single, batch = st.tabs(["✍️ Sentence", "📁 Dataset"])

    with single:
        text = st.text_area("Enter a code-switched sentence", key="user_text",
                            height=120, max_chars=MAX_TRANSLATE_CHARS,
                            placeholder="Example: I am very happy இன்று")
        if st.button("🔍 Analyze sentence", type="primary"):
            st.session_state.pop("translations", None)
            if text.strip():
                st.session_state.analysis = analyze(text)
            else:
                st.session_state.pop("analysis", None)
                st.error("Please enter a sentence.")
        if "analysis" in st.session_state:
            show_analysis(st.session_state.analysis)

    with batch:
        show_dataset()


if __name__ == "__main__":
    main()