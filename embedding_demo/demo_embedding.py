"""Pre-trained vectors trained on a part of the Google News dataset
(about 100 billion words). The model contains 300-dimensional vectors
for 3 million words and phrases. The phrases were obtained using
a simple data-driven approach described in 
'Distributed Representations of Words and Phrases and their 
Compositionality'"""

import gensim.downloader as api
import numpy as np

# Load the pre-trained Word2Vec model (downloads on first run, ~1.6GB)
model = api.load("word2vec-google-news-300")
word_vectors = model

# ---------------------------------------------------------
# 1. Vector dimensions
#    Every word is represented as a 300-dimensional vector
# ---------------------------------------------------------
print("=" * 50)
print("Vector dimensionality for 'computer':")
print(f"  Dimensions : {len(word_vectors['computer'])}")

# ---------------------------------------------------------
# 2. Analogy: king + woman - man ≈ ?
#    Classic demo of semantic arithmetic in word embeddings
# ---------------------------------------------------------
print("\n" + "=" * 50)
print("Analogy — king + woman - man:")
results = word_vectors.most_similar(positive=['king', 'woman'], negative=['man'], topn=10)
for rank, (word, score) in enumerate(results, 1):
    print(f"  {rank:2}. {word:<20} similarity: {score:.4f}")

# ---------------------------------------------------------
# 3. Cosine similarity between word pairs
#    Score ranges from -1 (opposite) to 1 (identical)
#    Semantically related words should score higher
# ---------------------------------------------------------
print("\n" + "=" * 50)
print("Cosine similarity between word pairs:")
pairs = [('woman', 'man'), ('king', 'queen'), ('uncle', 'aunt'),
         ('boy', 'girl'), ('water', 'paper')]
for w1, w2 in pairs:
    score = word_vectors.similarity(w1, w2)
    print(f"  {w1:<15} <-> {w2:<15}  similarity: {score:.4f}")

# ---------------------------------------------------------
# 4. Most similar words to 'tower'
# ---------------------------------------------------------
print("\n" + "=" * 50)
print("Top 5 words most similar to 'tower':")
for rank, (word, score) in enumerate(word_vectors.most_similar("tower", topn=5), 1):
    print(f"  {rank}. {word:<20} similarity: {score:.4f}")

# ---------------------------------------------------------
# 5. Vector difference magnitude
#    A small magnitude means the two words occupy a similar
#    region in the embedding space (similar concept).
#    A large magnitude means they are far apart.
# ---------------------------------------------------------
print("\n" + "=" * 50)
print("Vector difference magnitudes (smaller = more related):")

# Words to compare
word_pairs = [('man', 'woman'), ('semiconductor', 'earthworm'), ('nephew', 'niece')]

for word1, word2 in word_pairs:
    diff = model[word1] - model[word2]
    magnitude = np.linalg.norm(diff)
    print(f"  |{word1} - {word2}|{' ' * (30 - len(word1) - len(word2))}= {magnitude:.4f}")

print("=" * 50)

