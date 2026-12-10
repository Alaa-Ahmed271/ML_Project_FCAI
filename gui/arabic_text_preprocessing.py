"""Arabic SMS preprocessing - used by the notebook AND by the GUI.
Every message must go through preprocess() before it is given to a saved model."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import ISRIStemmer, SnowballStemmer
from nltk.stem.arlstem import ARLSTem

nltk.download('stopwords', quiet=True)

# ---------- 1. HTML ----------
def remove_html(text):
    return re.sub(r'<[^>]+>', ' ', str(text))

# ---------- 2. URLs and anonymisation tags ----------
URL_PATTERN = (r'(?:hxxps?|https?|ftp)://[\x21-\x7E]+'       # hxxp(s):// or http(s)://
               r'|www[\.\[][\x21-\x7E]+'                     # www.  /  www[.]
               r'|[\x21-\x7E]*\[\.\][\x21-\x7E]*'            # anything defanged with [.]
               r'|\b[a-z0-9-]+\.[a-z]{2,}/[\x21-\x7E]*')     # bare domain with a path

def mask_urls_and_tags(text):
    text = re.sub(URL_PATTERN, ' urltoken ', text, flags=re.I)
    return re.sub(r'\[([A-Z_]+)\]', lambda m: ' tag' + m.group(1).replace('_', '').lower() + ' ', text)

# ---------- 4. Arabic normalisation ----------
DIACRITICS = re.compile(r'[\u0617-\u061A\u064B-\u0652\u0670]')

def normalize_arabic(text):
    text = DIACRITICS.sub('', text)              # tashkeel
    text = text.replace('\u0640', '')            # tatweel
    text = re.sub('[إأآٱ]', 'ا', text)           # alef variants
    text = text.replace('ى', 'ي')                # alef maqsura -> yaa
    text = text.replace('ة', 'ه')                # taa marbuta -> haa
    return re.sub(r'(.)\1{2,}', r'\1', text)     # elongation

# ---------- 5. Numbers ----------
def remove_numbers(text):
    return re.sub(r'[0-9\u0660-\u0669\u06F0-\u06F9]+', ' ', text)

# ---------- 6. Punctuation & emojis ----------
def remove_punct(text):
    return re.sub(r'[^\u0621-\u064Aa-z\s]', ' ', text)   # keep Arabic letters, Latin letters, spaces

# ---------- 7. Stop-words ----------
# Words in NLTK's list that are informative for spam / ham (or are negations) are kept.
keep_words = {'لا', 'لم', 'لن', 'ما', 'ليس', 'غير',      # negations
              'ريال', 'الآن', 'هنا', 'هلا'}              # "pay now", "click here", casual greeting
# subtract AFTER normalising: some list entries (e.g. 'هلّا') collapse to a kept word ('هلا')
stopwords_ar = ({normalize_arabic(w) for w in stopwords.words('arabic')}
                - {normalize_arabic(w) for w in keep_words})

def clean_text(text):
    """Steps 1-7. Returns the list of cleaned tokens."""
    text = remove_html(text)
    text = mask_urls_and_tags(text)
    text = text.lower()
    text = normalize_arabic(text)
    text = remove_numbers(text)
    text = remove_punct(text)
    return [t for t in text.split() if t not in stopwords_ar]

# ---------- 8. Stemming ----------
AR_LETTERS = re.compile(r'[\u0621-\u064A]')

STEMMERS = {'no stemming': None, 'ISRI': ISRIStemmer(),
            'Snowball': SnowballStemmer('arabic'), 'ARLSTem': ARLSTem()}

def stem_tokens(tokens, stemmer):
    """Stem Arabic tokens only; Latin tokens / urltoken / tagxxx stay untouched."""
    if stemmer is None:
        return ' '.join(tokens)
    return ' '.join(stemmer.stem(w) if AR_LETTERS.search(w) else w for w in tokens)

# ---------- full pipeline for ONE raw message ----------
def preprocess(message, stemmer_name='no stemming'):
    return stem_tokens(clean_text(message), STEMMERS[stemmer_name])

def predict_message(model, message, stemmer_name, class_names=('Not spam', 'Spam')):
    """Raw message -> label. `model` is a saved pipeline, `stemmer_name` comes from the metadata file."""
    return class_names[int(model.predict([preprocess(message, stemmer_name)])[0])]
