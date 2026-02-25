#!/usr/bin/env python3
"""
Embedding Sandbox - Test different embedding models and compare similarity scores.
Usage: python embedding_sandbox.py
"""

from sentence_transformers import SentenceTransformer
import numpy as np

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def print_welcome():
    """Print welcome message explaining how embeddings work."""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                         EMBEDDING SANDBOX                                    ║
║                    Understanding How Semantic Search Works                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Welcome! This sandbox helps you understand how the app finds relevant content.

WHAT ARE EMBEDDINGS?
────────────────────
Embeddings are a way to represent text as a list of numbers (a "vector").
Think of it like giving each piece of text a unique coordinate in a
high-dimensional space. Texts with similar meanings end up near each other.

For example:
  • "happy" and "joyful" → close together (similar meaning)
  • "happy" and "refrigerator" → far apart (unrelated meaning)

This is how the app understands what you're looking for—not by matching exact
words, but by understanding meaning.

HOW IT WORKS
────────────
1. Your text is broken into tokens (word pieces)
2. Each token passes through layers of the neural network
3. The network outputs a fixed-size vector (e.g., 384 numbers)
4. We compare vectors using "cosine similarity" (1.0 = identical, 0 = unrelated)

PRIVACY & ON-DEVICE PROCESSING
──────────────────────────────
All embedding computation happens entirely on YOUR device. Your text is never
sent to any external server. The model runs locally using your computer's CPU.

This is fundamentally different from cloud AI services—there's no "phoning home,"
no data collection, and no internet required once the model is downloaded.

The model itself is just math: matrix multiplications and simple operations.
It doesn't "think" or "understand" in a human sense—it recognizes statistical
patterns learned from text during training.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

def main():
    print_welcome()

    # Model options to try:
    # - "all-MiniLM-L6-v2" (22MB, 384 dim, fast, good quality)
    # - "all-mpnet-base-v2" (420MB, 768 dim, best quality)
    # - "paraphrase-MiniLM-L6-v2" (22MB, 384 dim, good for paraphrase)
    # - "multi-qa-MiniLM-L6-cos-v1" (22MB, 384 dim, optimized for Q&A)

    model_name = "all-MiniLM-L6-v2"
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")
    print("-" * 60)

    while True:
        print("\nEnter two texts to compare (or 'q' to quit, 'm' to change model):")

        text1 = input("Text 1: ").strip()
        if text1.lower() == 'q':
            break
        if text1.lower() == 'm':
            model_name = input("Model name: ").strip()
            print(f"Loading model: {model_name}")
            model = SentenceTransformer(model_name)
            print(f"Model loaded. Embedding dimension: {model.get_sentence_embedding_dimension()}")
            continue

        text2 = input("Text 2: ").strip()
        if text2.lower() == 'q':
            break

        # Generate embeddings
        emb1 = model.encode(text1)
        emb2 = model.encode(text2)

        # Calculate similarity
        similarity = cosine_similarity(emb1, emb2)

        print(f"\nSimilarity: {similarity:.4f}")
        print(f"Dimension: {len(emb1)}")

if __name__ == "__main__":
    main()
