import html
from functools import lru_cache
import re
import string

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for pkg in ['punkt_tab', 'stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger_eng']:
    nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words('english')) - {'not', 'no', 'nor'}
lemmatizer = WordNetLemmatizer()
POS = {'J': wordnet.ADJ, 'V': wordnet.VERB, 'N': wordnet.NOUN, 'R': wordnet.ADV}
PUNCT_TABLE = str.maketrans(string.punctuation, ' ' * len(string.punctuation))

@lru_cache(maxsize=None)
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r'</?[a-zA-Z][^>]*>|<#>', ' ', text)
    text = text.lower().replace('’', "'")
    text = re.sub(r"\bcan't\b", 'can not', text)
    text = re.sub(r"\bwon't\b", 'will not', text)
    text = re.sub(r"n't\b", ' not', text)
    text = re.sub(r"'(s|m|re|ve|ll|d)\b", ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = text.replace('£', ' ')
    tokens = word_tokenize(text.translate(PUNCT_TABLE))
    tokens = [(w, t) for w, t in nltk.pos_tag(tokens) if w not in STOPWORDS]
    return ' '.join(lemmatizer.lemmatize(w, POS.get(t[0], wordnet.NOUN)) for w, t in tokens)
