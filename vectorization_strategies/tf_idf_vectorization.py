import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from library_type import LibraryType

class TfIdfVectorization:
    def __init__(self,
                 text: list,
                 library_type: LibraryType = LibraryType.TENSORFLOW,
                 max_features=1000):
        self.text = text
        self.library_type = library_type
        self.max_features = max_features
        self.vectorizer = None
        self.vectors = None
        self.vocabulary = None

    def vectorize(self):
        if self.library_type == LibraryType.TENSORFLOW:
            self.vectorizer = TextVectorization(max_tokens=self.max_features, output_mode='tf-idf')
            self.vectorizer.adapt(self.text)
            self.vectors = self.vectorizer(self.text).numpy()
        elif self.library_type == LibraryType.SKLEARN:
            self.vectorizer = TfidfVectorizer(max_features=self.max_features)
            self.vectors = self.vectorizer.fit_transform(self.text)

    def get_vocabulary(self):
        if self.library_type == LibraryType.TENSORFLOW:
            self.vocabulary = self.vectorizer.get_vocabulary()
        elif self.library_type == LibraryType.SKLEARN:
            self.vocabulary = self.vectorizer.get_feature_names_out().tolist()
        return self.vocabulary

    def get_vectors(self):
        return self.vectors
