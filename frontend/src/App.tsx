import { useState, useRef, useEffect, useCallback } from 'react';
import './index.css';

interface MatchResult {
  name: string;
  display_name: string;
  category: string;
  score: number;
  screenshot: string;
}

interface MatchResponse {
  matches: MatchResult[];
  top_match: MatchResult | null;
  threshold: number;
  error?: string;
}

const WS_URL = 'ws://localhost:8765';

/**
 * Crop canvas to the bounding box of drawn content so the embedding
 * focuses on the actual doodle rather than empty white space.
 */
function cropCanvasToContent(canvas: HTMLCanvasElement): string {
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas.toDataURL('image/png');

  const { width, height } = canvas;
  const imageData = ctx.getImageData(0, 0, width, height);
  const { data } = imageData;

  let minX = width, minY = height, maxX = 0, maxY = 0;
  let hasContent = false;

  // Scan for non-white pixels (threshold to handle anti-aliasing)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      // If pixel is not near-white, it's content
      if (r < 240 || g < 240 || b < 240) {
        hasContent = true;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  // If there's no drawing content, return full canvas
  if (!hasContent) return canvas.toDataURL('image/png');

  // Add padding around the content (20% of the content size, min 30px)
  const cw = maxX - minX;
  const ch = maxY - minY;
  const padX = Math.max(30, Math.round(cw * 0.2));
  const padY = Math.max(30, Math.round(ch * 0.2));

  const cropX = Math.max(0, minX - padX);
  const cropY = Math.max(0, minY - padY);
  const cropW = Math.min(width - cropX, cw + padX * 2);
  const cropH = Math.min(height - cropY, ch + padY * 2);

  // Create a new canvas with the cropped content
  const cropCanvas = document.createElement('canvas');
  cropCanvas.width = cropW;
  cropCanvas.height = cropH;
  const cropCtx = cropCanvas.getContext('2d');
  if (!cropCtx) return canvas.toDataURL('image/png');

  // Fill with white background first
  cropCtx.fillStyle = '#ffffff';
  cropCtx.fillRect(0, 0, cropW, cropH);
  // Draw the cropped region
  cropCtx.drawImage(canvas, cropX, cropY, cropW, cropH, 0, 0, cropW, cropH);

  return cropCanvas.toDataURL('image/png');
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [tool, setTool] = useState<'pen' | 'eraser'>('pen');
  const [brushSize, setBrushSize] = useState(3);
  const [wsConnected, setWsConnected] = useState(false);
  const [isMatching, setIsMatching] = useState(false);
  const [result, setResult] = useState<MatchResponse | null>(null);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const wsRef = useRef<WebSocket | null>(null);
  const lastPosRef = useRef<{ x: number; y: number } | null>(null);

  // ── WebSocket Connection ───────────────────────────────────────────────
  useEffect(() => {
    const connect = () => {
      const ws = new WebSocket(WS_URL);

      ws.onopen = () => {
        setWsConnected(true);
        console.log('Connected to orchestrator');
      };

      ws.onmessage = (event) => {
        const data: MatchResponse = JSON.parse(event.data);
        setResult(data);
        setSelectedIdx(0);
        setIsMatching(false);
      };

      ws.onclose = () => {
        setWsConnected(false);
        console.log('Disconnected from orchestrator');
        setTimeout(connect, 3000);
      };

      ws.onerror = () => {
        ws.close();
      };

      wsRef.current = ws;
    };

    connect();
    return () => wsRef.current?.close();
  }, []);

  // ── Canvas Setup ───────────────────────────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    canvas.width = 560;
    canvas.height = 440;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
  }, []);

  // ── Drawing Handlers ──────────────────────────────────────────────────
  const getPos = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current!;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const startDraw = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.stopPropagation();
    setIsDrawing(true);
    lastPosRef.current = getPos(e);
  };

  const draw = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!isDrawing) return;
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!ctx || !canvas) return;

    const pos = getPos(e);
    const last = lastPosRef.current;
    if (!last) return;

    ctx.beginPath();
    ctx.moveTo(last.x, last.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.strokeStyle = tool === 'eraser' ? '#ffffff' : '#111111';
    ctx.lineWidth = tool === 'eraser' ? brushSize * 4 : brushSize;
    ctx.stroke();

    lastPosRef.current = pos;
  };

  const endDraw = () => {
    setIsDrawing(false);
    lastPosRef.current = null;
  };

  // ── Actions ────────────────────────────────────────────────────────────
  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!ctx || !canvas) return;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setResult(null);
    setSelectedIdx(0);
  }, []);

  const matchSketch = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;

    setIsMatching(true);

    // Crop to the actual drawing content to improve embedding accuracy
    const dataUrl = cropCanvasToContent(canvas);

    wsRef.current.send(JSON.stringify({
      action: 'match',
      image: dataUrl,
    }));
  }, []);

  // ── Score helpers ──────────────────────────────────────────────────────
  const scoreClass = (score: number) => {
    if (score >= 0.65) return 'score-high';
    if (score >= 0.50) return 'score-med';
    return 'score-low';
  };

  const candidates = result?.matches || [];
  const displayMatch = candidates.length > 0 ? candidates[selectedIdx] : result?.top_match ?? null;

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-brand">
          <h1>Doodle Detector</h1>
          <span className="badge">Gemini Embedding 2</span>
        </div>
        <div className="header-status">
          <span className={`status-dot ${wsConnected ? '' : 'disconnected'}`} />
          {wsConnected ? 'Orchestrator Connected' : 'Connecting...'}
        </div>
      </header>

      <div className="main-content">
        {/* Left: Canvas */}
        <div className="canvas-panel">
          <div className="canvas-toolbar">
            <div className="tool-group">
              <button
                className={tool === 'pen' ? 'active' : ''}
                onPointerDown={(e) => { e.stopPropagation(); setTool('pen'); }}
              >
                ✏️ Pen
              </button>
              <button
                className={tool === 'eraser' ? 'active' : ''}
                onPointerDown={(e) => { e.stopPropagation(); setTool('eraser'); }}
              >
                🧹 Eraser
              </button>
            </div>

            <div className="tool-group">
              {[2, 3, 5].map((size) => (
                <button
                  key={size}
                  className={`size-btn ${brushSize === size ? 'active' : ''}`}
                  onPointerDown={(e) => { e.stopPropagation(); setBrushSize(size); }}
                >
                  <span className="dot" style={{ width: size + 2, height: size + 2 }} />
                </button>
              ))}
            </div>

            <button onPointerDown={(e) => { e.stopPropagation(); clearCanvas(); }}>
              🗑️ Clear
            </button>

            <button
              className={`match-btn ${isMatching ? 'loading' : ''}`}
              onClick={matchSketch}
              disabled={!wsConnected || isMatching}
            >
              {isMatching ? '⏳ Matching...' : '🔍 Match'}
            </button>
          </div>

          <div className="canvas-wrapper">
            <div className="canvas-container">
              <canvas
                ref={canvasRef}
                onMouseDown={startDraw}
                onMouseMove={draw}
                onMouseUp={endDraw}
                onMouseLeave={endDraw}
              />
            </div>
          </div>
        </div>

        {/* Right: Results */}
        <div className="result-panel">
          <div className="result-header">
            <h2>Match Result</h2>
            {displayMatch && (
              <span className={`score-value ${scoreClass(displayMatch.score)}`}>
                {(displayMatch.score * 100).toFixed(1)}%
              </span>
            )}
          </div>

          <div className="result-body">
            {!displayMatch && !isMatching && (
              <div className="empty-state">
                <div className="icon">✍️</div>
                <p>Draw an emoji or shape on the canvas and click <strong>Match</strong> to find what it is!</p>
              </div>
            )}

            {displayMatch && (
              <div className="match-card">
                <div className="match-card-header">
                  <div className="match-info">
                    <h3>{displayMatch.display_name}</h3>
                    <span className={`category-badge ${displayMatch.category}`}>
                      {displayMatch.category}
                    </span>
                  </div>
                  <div className={`score-gauge ${scoreClass(displayMatch.score)}`}>
                    <div className="score-bar">
                      <div
                        className="score-bar-fill"
                        style={{ width: `${displayMatch.score * 100}%` }}
                      />
                    </div>
                    <span className="score-value">
                      {(displayMatch.score * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>

                {displayMatch.screenshot && (
                  <div className="match-preview">
                    <img
                      src={`data:image/png;base64,${displayMatch.screenshot}`}
                      alt={displayMatch.display_name}
                    />
                  </div>
                )}

                {candidates.length > 1 && (
                  <div className="candidates-strip">
                    {candidates.map((c, idx) => (
                      <div
                        className={`candidate ${idx === selectedIdx ? 'selected' : ''}`}
                        key={c.name}
                        onClick={() => { setSelectedIdx(idx); }}
                      >
                        {c.screenshot && (
                          <img
                            src={`data:image/png;base64,${c.screenshot}`}
                            alt={c.display_name}
                          />
                        )}
                        <span className="name">{c.display_name}</span>
                        <span className="cand-score">
                          {(c.score * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
