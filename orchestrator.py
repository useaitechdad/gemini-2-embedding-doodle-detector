"""
Doodle Detector: WebSocket Orchestrator
=======================================
Receives doodle images (as base64 PNG) from the frontend canvas,
embeds them via Gemini Embedding 2, queries ChromaDB for the nearest
emoji match, and returns the results.
"""

import os
import sys
import json
import asyncio
import base64
import argparse
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb
import websockets

# ── Configuration ──────────────────────────────────────────────────────────────
load_dotenv()

MODEL = "gemini-embedding-2-preview"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
EMOJIS_DIR = Path(__file__).parent / "emojis"
COLLECTION_NAME = "doodle_emojis"


class SketchOrchestrator:
    def __init__(self, dimensions: int = 768, threshold: float = 0.45):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("ERROR: GEMINI_API_KEY not found in .env")
            sys.exit(1)

        self.dimensions = dimensions
        self.threshold = threshold
        self.gemini = genai.Client(api_key=api_key)
        self.chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.chroma.get_collection(COLLECTION_NAME)

        count = self.collection.count()
        print(f"  ChromaDB loaded: {count} emojis indexed")

    def embed_sketch(self, image_bytes: bytes) -> list[float]:
        """Embed a sketch image using Gemini Embedding 2."""
        result = self.gemini.models.embed_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png",
                ),
            ],
            config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
        )
        vec = np.array(result.embeddings[0].values)
        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def match(self, image_bytes: bytes) -> dict:
        """Embed sketch and find top matches in ChromaDB."""
        try:
            embedding = self.embed_sketch(image_bytes)
        except Exception as e:
            return {"error": str(e), "matches": []}

        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=5,
            include=["metadatas", "documents", "distances"],
        )

        matches = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            similarity = 1 - distance  # cosine distance → similarity

            meta = results["metadatas"][0][i]

            # Read emoji image as base64 for the frontend
            image_path = EMOJIS_DIR / meta.get("image", "")
            image_b64 = ""
            if image_path.exists():
                with open(image_path, "rb") as f:
                    image_b64 = base64.b64encode(f.read()).decode("utf-8")

            matches.append({
                "name": results["ids"][0][i],
                "display_name": meta.get("display_name", ""),
                "category": meta.get("category", ""),
                "score": round(similarity, 4),
                "screenshot": image_b64,
            })

        # Filter by threshold
        top_match = matches[0] if matches and matches[0]["score"] >= self.threshold else None

        return {
            "matches": matches[:3],
            "top_match": top_match,
            "threshold": self.threshold,
        }


async def handle_connection(websocket, orchestrator: SketchOrchestrator):
    """Handle a single WebSocket connection."""
    remote = websocket.remote_address
    print(f"  Client connected: {remote}")

    try:
        async for message in websocket:
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                await websocket.send(json.dumps({"error": "Invalid JSON"}))
                continue

            action = data.get("action")

            if action == "match":
                # Expect base64 PNG in data.image
                image_b64 = data.get("image", "")
                if not image_b64:
                    await websocket.send(json.dumps({"error": "No image provided"}))
                    continue

                # Strip data URL prefix if present
                if "," in image_b64:
                    image_b64 = image_b64.split(",", 1)[1]

                image_bytes = base64.b64decode(image_b64)
                print(f"  Matching sketch ({len(image_bytes)} bytes)...", end=" ", flush=True)

                # Run embedding in thread pool to avoid blocking
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, orchestrator.match, image_bytes)

                if result.get("top_match"):
                    top = result["top_match"]
                    print(f"-> {top['display_name']} ({top['score']:.4f})")
                else:
                    print("-> No confident match")

                await websocket.send(json.dumps(result))

            elif action == "ping":
                await websocket.send(json.dumps({"action": "pong"}))

            else:
                await websocket.send(json.dumps({"error": f"Unknown action: {action}"}))

    except websockets.exceptions.ConnectionClosed:
        print(f"  Client disconnected: {remote}")


async def main(port: int, dimensions: int, threshold: float):
    print(f"\n{'='*60}")
    print(f"  Doodle Detector Orchestrator")
    print(f"  WebSocket: ws://localhost:{port}")
    print(f"  Dimensions: {dimensions} | Threshold: {threshold}")
    print(f"{'='*60}\n")

    orchestrator = SketchOrchestrator(dimensions=dimensions, threshold=threshold)

    print(f"\n  Server ready. Waiting for connections...\n")

    async with websockets.serve(
        lambda ws: handle_connection(ws, orchestrator),
        "localhost",
        port,
    ):
        await asyncio.Future()  # Run forever


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sketch-to-Component Orchestrator")
    parser.add_argument("--port", type=int, default=8765, help="WebSocket port")
    parser.add_argument("--threshold", type=float, default=0.45, help="Match confidence threshold")
    parser.add_argument("--dims", type=int, default=768, help="Embedding dimensions")
    args = parser.parse_args()

    asyncio.run(main(args.port, args.dims, args.threshold))
