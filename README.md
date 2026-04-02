# 🎨 Doodle Detector

Draw emojis and shapes on a canvas. Gemini Embedding 2 recognizes them in real-time using multimodal vector similarity.

## Prerequisites

- Python 3.11+
- Node.js 18+
- [Gemini API Key](https://aistudio.google.com/apikey)

## Setup

### 1. Clone & Install Python deps

```bash
git clone <repo-url>
cd sketch-to-component
pip install -r requirements.txt
```

### 2. Add your API key

```bash
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY
```

### 3. Index the emoji library

This embeds all 20 reference emoji images into ChromaDB (one-time step):

```bash
python3 index_emojis.py
```

### 4. Start the orchestrator

```bash
python3 orchestrator.py
```

You should see:

```
Doodle Detector Orchestrator
WebSocket: ws://localhost:8765
ChromaDB loaded: 20 emojis indexed
Server ready. Waiting for connections...
```

### 5. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** — draw an emoji and click **Match**.

## How It Works

1. You draw on the HTML5 canvas
2. The drawing is cropped and sent to the orchestrator via WebSocket
3. Gemini Embedding 2 converts the doodle into a 768-dim vector
4. ChromaDB finds the nearest emoji by cosine similarity
5. Top 3 matches are returned with confidence scores

## Included Emojis (20)

⭐ Star · ❤️ Heart · 😀 Smiley · ☀️ Sun · 🌙 Moon · ⚡ Lightning · 🔥 Fire · 🏠 House · 🌳 Tree · 🌸 Flower · ✅ Checkmark · ❌ X Mark · ⬆️ Arrow · 🔺 Triangle · 💎 Diamond · 🔔 Bell · ☂️ Umbrella · 💡 Lightbulb · 🎵 Music Note · ❄️ Snowflake

## Tech Stack

| Layer | Technology |
|---|---|
| Embedding | Gemini Embedding 2 (`gemini-embedding-2-preview`) |
| Vector DB | ChromaDB (local, persistent) |
| Backend | Python + WebSockets |
| Frontend | React + Vite + TypeScript |
