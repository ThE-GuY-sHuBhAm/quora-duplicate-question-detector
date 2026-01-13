import nltk
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')


import re
import string
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# initialize once
lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words("english"))


def get_wordnet_pos(treebank_tag):
    """
    Convert POS tag to a format WordNetLemmatizer understands
    """
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    elif treebank_tag.startswith("V"):
        return wordnet.VERB
    elif treebank_tag.startswith("N"):
        return wordnet.NOUN
    elif treebank_tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN


def lemmatize_sentence(sentence: str) -> str:
    words = sentence.split()
    pos_tags = nltk.pos_tag(words)

    lemmatized_words = [
        lemmatizer.lemmatize(word, get_wordnet_pos(pos))
        for word, pos in pos_tags
    ]

    return " ".join(lemmatized_words)


def preprocess(text: str) -> str:
    """
    Preprocess text EXACTLY like training:
    - lowercase
    - clean noise
    - lemmatize with POS
    """

    if not text:
        return ""

    # lowercase
    text = text.lower().strip()

    # remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # remove HTML
    text = re.sub(r"<.*?>", "", text)

    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # remove numbers
    text = re.sub(r"\d+", "", text)

    # normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    # lemmatize (CRITICAL)
    text = lemmatize_sentence(text)

    return text
