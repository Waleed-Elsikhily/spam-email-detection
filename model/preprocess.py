import re
import nltk
import contractions
import emoji

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|https\S+|www\s+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = emoji.demojize(text, delimiters=(' ', ' '))
    text = contractions.fix(text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)

    negations = {'nor', 'not', 'no', 'never'}

    stop_words = set(stopwords.words('english')) - negations

    tokens = [word for word in tokens if word not in stop_words]

    lemmatizer = WordNetLemmatizer()

    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return '  '.join(tokens)