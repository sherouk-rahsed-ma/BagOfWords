from enum import Enum
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
from library_type import LibraryType

class FrequencyVectorization:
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
            self.vectorizer = TextVectorization(max_tokens=self.max_features, output_mode='count')
            self.vectorizer.adapt(self.text)
            count_vectors = self.vectorizer(self.text).numpy()
            self.vectors = count_vectors / np.sum(count_vectors, axis=1, keepdims=True)
        elif self.library_type == LibraryType.SKLEARN:
            self.vectorizer = CountVectorizer(max_features=self.max_features)
            count_vectors = self.vectorizer.fit_transform(self.text)
            # Convert to frequencies ----- Got It From DeepSeek as I don't understand
            self.vectors = count_vectors.astype(float)
            row_sums = self.vectors.sum(axis=1)
            row_sums[row_sums == 0] = 1
            self.vectors = self.vectors / row_sums

    def get_vocabulary(self):
        if self.library_type == LibraryType.TENSORFLOW:
            self.vocabulary = self.vectorizer.get_vocabulary()
        elif self.library_type == LibraryType.SKLEARN:
            self.vocabulary = self.vectorizer.get_feature_names_out().tolist()
        return self.vocabulary

    def get_vectors(self):
        return self.vectors