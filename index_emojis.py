"""
Doodle Detector: Emoji Library Indexer
======================================
Reads emojis/manifest.json, embeds all emoji images via Gemini Embedding 2,
and stores the vectors + metadata in a persistent ChromaDB collection.
"""

import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb

# ── Configuration ──────────────────────────────────────────────────────────────
load_dotenv()

MODEL = "gemini-embedding-2-preview"
DIMENSIONS = 768
COLLECTION_NAME = "doodle_emojis"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
EMOJIS_DIR = Path(__file__).parent / "emojis"


def load_image_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def embed_image(client: genai.Client, image_bytes: bytes) -> list[float]:
    result = client.models.embed_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png",
            ),
        ],
        config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
    )
    return result.embeddings[0].values


def normalize(vector: list[float]) -> list[float]:
    arr = np.array(vector)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr.tolist()


def main():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("ERROR: GEMINI_API_KEY not found in .env file.")
        sys.exit(1)

    # Load manifest
    manifest_path = EMOJIS_DIR / "manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)

    emojis = manifest["emojis"]
    print(f"\n{'='*60}")
    print(f"  Doodle Detector — Emoji Indexer")
    print(f"  Model: {MODEL} @ {DIMENSIONS} dimensions")
    print(f"  Emojis: {len(emojis)}")
    print(f"{'='*60}\n")

    # Initialize clients
    gemini_client = genai.Client(api_key=api_key)
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection if it exists
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        print("  Dropped existing collection.\n")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed and index each emoji
    ids = []
    embeddings = []
    metadatas = []

    for i, emoji in enumerate(emojis):
        name = emoji["name"]
        display = emoji["display_name"]
        category = emoji["category"]
        image_path = EMOJIS_DIR / emoji["image"]

        if not image_path.exists():
            print(f"  SKIP: Missing image {image_path}")
            continue

        print(f"  [{i+1:2d}/{len(emojis)}] {display:<25s}", end=" ", flush=True)

        try:
            vec = embed_image(gemini_client, load_image_bytes(image_path))
            vec = normalize(vec)
        except Exception as e:
            print(f"ERROR: {e}")
            time.sleep(2)
            continue

        ids.append(name)
        embeddings.append(vec)
        metadatas.append({
            "display_name": display,
            "category": category,
            "image": emoji["image"],
        })

        print(f"OK")

        if i < len(emojis) - 1:
            time.sleep(0.5)

    # Batch upsert into ChromaDB
    print(f"\n  Inserting {len(ids)} vectors into ChromaDB...")

    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    # Verification
    count = collection.count()
    print(f"  Collection '{COLLECTION_NAME}' now has {count} entries.\n")

    # Category breakdown
    categories = {}
    for m in metadatas:
        cat = m["category"]
        categories[cat] = categories.get(cat, 0) + 1

    print("  Category breakdown:")
    for cat, num in sorted(categories.items()):
        print(f"    {cat:<15s} {num} emojis")

    # Sanity check
    print(f"\n  Sanity check: querying 'star' image...")
    star_vec = embeddings[ids.index("star")]
    results = collection.query(
        query_embeddings=[star_vec],
        n_results=3,
    )
    print(f"  Top 3 matches:")
    for j, (id_, dist) in enumerate(zip(results["ids"][0], results["distances"][0])):
        score = 1 - dist
        print(f"    {j+1}. {id_:<25s} similarity: {score:.4f}")

    print(f"\n{'='*60}")
    print(f"  INDEX COMPLETE. Ready for doodle detection.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
