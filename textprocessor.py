import re
from typing import List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


# Télécharger les ressources NLTK nécessaires
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


class TextPreprocessor:
    """
    Classe pour prétraiter le texte des tweets.
    """

    def __init__(self, remove_stopwords: bool = True, stem: bool = False, lemmmatize: bool = False):
        """
        Args:
            remove_stopwords: Supprimer les stopwords
            stem: Appliquer le stemming
            lemmmatize: Appliquer le lemmatization
        """
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.lemmatize = lemmmatize

        if remove_stopwords:
            try:
                self.stop_words = set(stopwords.words('english'))
            except LookupError:
                nltk.download('stopwords', quiet=True)
                self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = set()

        if stem:
            self.stemmer = PorterStemmer()
        else:
            self.stemmer = None

        if lemmmatize:
            self.lemmatizer = nltk.stem.WordNetLemmatizer()
        else:
            self.lemmatizer = None

    def clean_text(self, text: str) -> str:
        """
        Nettoie un texte de tweet.

        Args:
            text: Texte brut

        Returns:
            Texte nettoyé
        """
        if not isinstance(text, str):
            return ""

        # Convertir en minuscules
        text = text.lower()

        # Supprimer les URLs
        text = re.sub(
            r'http\S+|www\.\S+|https\S+',
            '',
            text,
            flags=re.MULTILINE
            )

        # Supprimer les mentions (@username)
        text = re.sub(r'@\w+', '', text)

        # Supprimer les hashtags (garder le texte après #)
        text = re.sub(r'#(\w+)', r'\1', text)

        # Remplacer les répétitions de caractères (ex: "coooool" -> "cool")
        text = re.sub(r'(.)\1{2,}', r'\1', text)

        # Supprimer les caractères non-alphanumériques sauf espaces
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

        # Supprimer les espaces multiples
        text = re.sub(r'\s+', ' ', text)

        # Supprimer les espaces en début/fin
        text = text.strip()

        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenise un texte.

        Args:
            text: Texte nettoyé

        Returns:
            Liste de tokens
        """
        try:
            tokens = word_tokenize(text)
        except Exception:
            # Fallback simple si tokenize échoue
            tokens = text.split()

        # Filtrer les stopwords si demandé
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]



        # Appliquer le lemmatization si demandé
        if self.lemmatize and self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        else:
            # Si pas de lemmatization, utiliser le stemming si disponible
            # Appliquer le stemming si demandé
            if self.stem and self.stemmer:
                tokens = [self.stemmer.stem(t) for t in tokens]

        return tokens

    def preprocess(self, text: str) -> str:
        """
        Prétraite un texte complet (nettoyage + tokenisation + rejoin).

        Args:
            text: Texte brut

        Returns:
            Texte prétraité
        """
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        return ' '.join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Prétraite une liste de textes.

        Args:
            texts: Liste de textes bruts

        Returns:
            Liste de textes prétraités
        """
        return [self.preprocess(text) for text in texts]
