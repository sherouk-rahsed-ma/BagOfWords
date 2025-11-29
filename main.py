import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from vectorization_strategies.count_vectorization import CountVectorization
from vectorization_strategies.frequency_vectorization import FrequencyVectorization
from vectorization_strategies.tf_idf_vectorization import TfIdfVectorization
from library_type import LibraryType

def main():
    print("🚀 SIMPLE VECTORIZATION EXPERIMENTS")
    print("Follow along step by step!\n")

    execute_count_vectorization()
    execute_frequency_vectorization()
    execute_tf_idf_vectorization()
    compare_keras_vs_sklearn()

    print("\n✅ All experiments completed!")

def create_sample_data():
    texts = [
        "I love this movie it is great",
        "This film is terrible and boring",
        "Amazing acting wonderful story",
        "Bad movie waste of time",
        "Excellent fantastic perfect",
        "Horrible awful terrible"
    ]
    labels = [1, 0, 1, 0, 1, 0]  # 1=positive, 0=negative
    return texts, labels

def execute_count_vectorization():
    print("🧪 TEST 1.1: Count vectorization with Keras")
    print("=" * 40)
    texts, labels = create_sample_data()
    count_keras = CountVectorization(texts, LibraryType.TENSORFLOW)
    count_keras.vectorize()
    vectors = count_keras.get_vectors()
    print("Input texts:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}' → label: {labels[i]}")
    print(f"\nOutput shape: {vectors.shape}")
    print(f"First vector (first 5 values): {vectors[0][:5]}")
    print(f"All vectors sum to ~1.0: {np.allclose(np.sum(vectors, axis=1), 1.0)}")
    print("=" * 60)

    print("🧪 TEST 1.2: Count vectorization with Sklearn")
    print("=" * 40)
    texts, labels = create_sample_data()
    count_sklearn = CountVectorization(texts, LibraryType.SKLEARN)
    count_sklearn.vectorize()
    vectors = count_sklearn.get_vectors()
    print("Input texts:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}' → label: {labels[i]}")
    print(f"\nOutput shape: {vectors.shape}")
    print(f"First vector (first 5 values): {vectors[0][:5]}")
    print(f"All vectors sum to ~1.0: {np.allclose(np.sum(vectors, axis=1), 1.0)}")
    print("*" * 60)

def execute_frequency_vectorization():
    print("🧪 TEST 2.1: Frequency vectorization with Keras")
    print("=" * 40)
    texts, labels = create_sample_data()
    frequency_keras = FrequencyVectorization(texts, LibraryType.TENSORFLOW)
    frequency_keras.vectorize()
    vectors = frequency_keras.get_vectors()
    print("Input texts:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}' → label: {labels[i]}")
    print(f"\nOutput shape: {vectors.shape}")
    print(f"First vector (first 5 values): {vectors[0][:5]}")
    print(f"All vectors sum to ~1.0: {np.allclose(np.sum(vectors, axis=1), 1.0)}")
    print("=" * 60)

    print("🧪 TEST 2.2: Frequency vectorization with Sklearn")
    print("=" * 40)
    texts, labels = create_sample_data()
    frequency_sklearn = FrequencyVectorization(texts, LibraryType.SKLEARN)
    frequency_sklearn.vectorize()
    vectors = frequency_sklearn.get_vectors()
    print("Input texts:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}' → label: {labels[i]}")
    print(f"\nOutput shape: {vectors.shape}")
    print(f"First vector (first 5 values): {vectors[0][:5]}")
    print(f"All vectors sum to ~1.0: {np.allclose(np.sum(vectors, axis=1), 1.0)}")
    print("*" * 60)

def execute_tf_idf_vectorization():
    print("🧪 TEST 3.1: TF-IDF vectorization with Keras")
    print("=" * 40)
    texts, labels = create_sample_data()
    tf_idf_keras = TfIdfVectorization(texts, LibraryType.TENSORFLOW)
    tf_idf_keras.vectorize()
    vectors = tf_idf_keras.get_vectors()
    print("Input texts:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}' → label: {labels[i]}")
    print(f"\nOutput shape: {vectors.shape}")
    print(f"First vector (first 5 values): {vectors[0][:5]}")
    print(f"All vectors sum to ~1.0: {np.allclose(np.sum(vectors, axis=1), 1.0)}")
    print("=" * 60)

    print("🧪 TEST 3.2: TF-IDF vectorization with Sklearn")
    print("=" * 40)
    texts, labels = create_sample_data()
    tf_idf_sklearn = TfIdfVectorization(texts, LibraryType.SKLEARN)
    tf_idf_sklearn.vectorize()
    vectors = tf_idf_sklearn .get_vectors()
    print("Input texts:")
    for i, text in enumerate(texts):
        print(f"  {i + 1}. '{text}' → label: {labels[i]}")
    print(f"\nOutput shape: {vectors.shape}")
    print(f"First vector (first 5 values): {vectors[0][:5]}")
    print(f"All vectors sum to ~1.0: {np.allclose(np.sum(vectors, axis=1), 1.0)}")
    print("*" * 60)

def compare_keras_vs_sklearn():
    print("\n" + "=" * 50)
    print("🎯 Compare Keras vs Sklearn {TF-IDF}")
    print("=" * 50)
    texts, labels = create_sample_data()
    tf_idf_keras = TfIdfVectorization(texts, LibraryType.TENSORFLOW)
    tf_idf_keras.vectorize()
    vectors_keras = tf_idf_keras.get_vectors()
    # Train a simple classifier
    model_keras = LogisticRegression()
    model_keras.fit(vectors_keras, labels)
    # Predict
    predictions_keras = model_keras.predict(vectors_keras)
    accuracy_keras = accuracy_score(labels, predictions_keras)

    tf_idf_sklearn = TfIdfVectorization(texts, LibraryType.SKLEARN)
    tf_idf_sklearn.vectorize()
    vectors_sklearn = tf_idf_sklearn.get_vectors()
    # Train a simple classifier
    model_sklearn = LogisticRegression()
    model_sklearn.fit(vectors_sklearn, labels)
    # Predict
    predictions_sklearn = model_sklearn.predict(vectors_sklearn)
    accuracy_sklearn = accuracy_score(labels, predictions_sklearn)

    print("Results:")
    print(f"  Accuracy(Keras):      {accuracy_keras:.2f}")
    print(f"  Predictions(Keras):   {predictions_keras}")
    print(f"  Accuracy(Sklearn):    {accuracy_sklearn:.2f}")
    print(f"  Predictions(Sklearn): {predictions_sklearn}")

