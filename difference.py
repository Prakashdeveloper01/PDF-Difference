# pdf_full_compare.py
import io
import base64
import difflib
from typing import List, Tuple, Dict

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware

import fitz  # PyMuPDF
from PIL import Image

import uvicorn

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------
# Utilities
# ---------------------------
def to_data_url_png_from_pix(pix) -> str:
    png_bytes = pix.tobytes("png")
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


def render_page_to_base64(page: fitz.Page, zoom: float = 2.0) -> str:
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return to_data_url_png_from_pix(pix)


# ---------------------------
# Text extraction helpers
# ---------------------------
def get_lines_with_rects(page: fitz.Page) -> List[Tuple[str, fitz.Rect]]:
    """
    Extract lines using page.get_text('dict') and return list of (text, rect)
    """
    out = []
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        if block.get("type", 0) != 0:  # text block
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            x0 = min(span["bbox"][0] for span in spans)
            y0 = min(span["bbox"][1] for span in spans)
            x1 = max(span["bbox"][2] for span in spans)
            y1 = max(span["bbox"][3] for span in spans)
            out.append((text, fitz.Rect(x0, y0, x1, y1)))
    return out


def get_words_with_rects(page: fitz.Page) -> List[Tuple[str, fitz.Rect]]:
    """
    Use page.get_text('words') which returns list of tuples:
    (x0, y0, x1, y1, "word", block_no, line_no, word_no)
    We'll sort them top->down left->right and return (word, rect).
    """
    words = page.get_text("words")  # unsorted
    # sort by y (top to bottom) then x (left to right)
    words.sort(key=lambda w: (round(w[1], 1), round(w[0], 1)))
    out = []
    for w in words:
        x0, y0, x1, y1, text = w[0], w[1], w[2], w[3], w[4]
        text = text.strip()
        if not text:
            continue
        out.append((text, fitz.Rect(x0, y0, x1, y1)))
    return out


def get_char_segments_from_spans(page: fitz.Page) -> List[Tuple[str, fitz.Rect]]:
    """
    Build a list of characters with approximate rects by iterating spans.
    Each span -> we approximate character width by span_bbox_width / len(text)
    Returns sequence of (char, rect) in visual order.
    """
    out = []
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not text:
                    continue
                x0, y0, x1, y1 = span["bbox"]
                width = x1 - x0
                n = len(text)
                if n <= 0:
                    continue
                # approximate per-character width (monospace assumption per span)
                char_w = width / n
                for i, ch in enumerate(text):
                    cx0 = x0 + i * char_w
                    cx1 = cx0 + char_w
                    rect = fitz.Rect(cx0, y0, cx1, y1)
                    out.append((ch, rect))
    return out


# ---------------------------
# Drawing helpers (annotations)
# ---------------------------
def add_filled_rect(page: fitz.Page, rect: fitz.Rect, color: Tuple[float, float, float], opacity: float = 0.35):
    """Add a filled rectangle annotation (semi-transparent)."""
    annot = page.add_rect_annot(rect)
    annot.set_colors(stroke=None, fill=color)
    annot.set_opacity(opacity)
    annot.update()


def add_strike_through(page: fitz.Page, rect: fitz.Rect, color: Tuple[float, float, float], width: float = 1.5):
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    mid_y = (y0 + y1) / 2
    p1 = fitz.Point(x0, mid_y)
    p2 = fitz.Point(x1, mid_y)
    line = page.add_line_annot(p1, p2)
    line.set_colors(stroke=color)
    line.set_border(width)
    line.update()


def add_underline(page: fitz.Page, rect: fitz.Rect, color: Tuple[float, float, float], width: float = 1.2):
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    y = y1 - (rect.height * 0.08)
    p1 = fitz.Point(x0, y)
    p2 = fitz.Point(x1, y)
    line = page.add_line_annot(p1, p2)
    line.set_colors(stroke=color)
    line.set_border(width)
    line.update()


# ---------------------------
# Diff engines (line/word/char)
# ---------------------------
def diff_lines_mode(page_a: fitz.Page, page_b: fitz.Page):
    """Compare by lines. Return rect lists for highlights."""
    lines_a = get_lines_with_rects(page_a) if page_a else []
    lines_b = get_lines_with_rects(page_b) if page_b else []
    seq_a = [t for t, r in lines_a]
    seq_b = [t for t, r in lines_b]
    sm = difflib.SequenceMatcher(a=seq_a, b=seq_b, autojunk=False)
    opcodes = sm.get_opcodes()
    highlights_a = []
    highlights_b = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if tag in ("replace", "delete"):
            # mark lines i1:i2 in A red
            for idx in range(i1, i2):
                if idx < len(lines_a):
                    highlights_a.append(lines_a[idx][1])
        if tag in ("replace", "insert"):
            # mark lines j1:j2 in B green
            for idx in range(j1, j2):
                if idx < len(lines_b):
                    highlights_b.append(lines_b[idx][1])
    return highlights_a, highlights_b


def diff_words_mode(page_a: fitz.Page, page_b: fitz.Page):
    """Compare by words. Return rect lists for highlights."""
    words_a = get_words_with_rects(page_a) if page_a else []
    words_b = get_words_with_rects(page_b) if page_b else []
    seq_a = [t for t, r in words_a]
    seq_b = [t for t, r in words_b]
    sm = difflib.SequenceMatcher(a=seq_a, b=seq_b, autojunk=False)
    opcodes = sm.get_opcodes()
    highlights_a = []
    highlights_b = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if tag in ("replace", "delete"):
            for idx in range(i1, i2):
                if idx < len(words_a):
                    highlights_a.append(words_a[idx][1])
        if tag in ("replace", "insert"):
            for idx in range(j1, j2):
                if idx < len(words_b):
                    highlights_b.append(words_b[idx][1])
    return highlights_a, highlights_b


def diff_chars_mode(page_a: fitz.Page, page_b: fitz.Page):
    """
    Character-level: we map characters (with approximate rects) and diff char sequences.
    Returns rectangles on page A and page B corresponding to differing char ranges.
    """
    chars_a = get_char_segments_from_spans(page_a) if page_a else []
    chars_b = get_char_segments_from_spans(page_b) if page_b else []
    seq_a = [c for c, r in chars_a]
    seq_b = [c for c, r in chars_b]
    sm = difflib.SequenceMatcher(a=seq_a, b=seq_b, autojunk=False)
    opcodes = sm.get_opcodes()
    highlights_a = []
    highlights_b = []
    # group contiguous character rects to larger rectangles for nicer highlight
    def group_char_rects(char_list, start, end):
        if start >= end:
            return None
        rects = [char_list[i][1] for i in range(start, end)]
        # union of rects
        x0 = min(r.x0 for r in rects)
        y0 = min(r.y0 for r in rects)
        x1 = max(r.x1 for r in rects)
        y1 = max(r.y1 for r in rects)
        return fitz.Rect(x0, y0, x1, y1)

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if tag in ("replace", "delete"):
            r = group_char_rects(chars_a, i1, i2)
            if r:
                highlights_a.append(r)
        if tag in ("replace", "insert"):
            r = group_char_rects(chars_b, j1, j2)
            if r:
                highlights_b.append(r)
    return highlights_a, highlights_b


# ---------------------------
# Main compare & highlight API
# ---------------------------
@app.post("/compare-and-highlight")
async def compare_and_highlight(pdf1: UploadFile = File(...),
                                pdf2: UploadFile = File(...),
                                mode: str = "word"):
    """
    mode: 'word' | 'line' | 'char'
    """
    try:
        b1 = await pdf1.read()
        b2 = await pdf2.read()
        doc1 = fitz.open(stream=b1, filetype="pdf")
        doc2 = fitz.open(stream=b2, filetype="pdf")

        max_pages = max(doc1.page_count, doc2.page_count)

        # collect per-page highlights
        highlights_doc1: Dict[int, List[fitz.Rect]] = {}
        highlights_doc2: Dict[int, List[fitz.Rect]] = {}

        for p in range(max_pages):
            page1 = doc1[p] if p < doc1.page_count else None
            page2 = doc2[p] if p < doc2.page_count else None

            # choose mode
            if mode == "line":
                h1, h2 = diff_lines_mode(page1, page2)
            elif mode == "char":
                h1, h2 = diff_chars_mode(page1, page2)
            else:  # default word
                h1, h2 = diff_words_mode(page1, page2)

            if h1:
                highlights_doc1[p] = h1
            if h2:
                highlights_doc2[p] = h2

        # Draw highlights on docs
        # Colors are floats 0..1
        red = (1.0, 0.0, 0.0)
        green = (0.0, 0.6, 0.0)
        # For doc1: red fill + strike-through
        for p_index, rects in highlights_doc1.items():
            page = doc1[p_index]
            for r in rects:
                # slightly expand rect for nicer appearance
                pad = max(1.0, 0.01 * (r.height + r.width))
                rect = fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
                add_filled_rect(page, rect, red, opacity=0.28)
                add_strike_through(page, rect, red, width=1.2)
        # For doc2: green fill + underline
        for p_index, rects in highlights_doc2.items():
            page = doc2[p_index]
            for r in rects:
                pad = max(1.0, 0.01 * (r.height + r.width))
                rect = fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
                add_filled_rect(page, rect, green, opacity=0.22)
                add_underline(page, rect, green, width=1.4)

        # Save highlighted PDFs to bytes
        out1 = io.BytesIO()
        out2 = io.BytesIO()
        doc1.save(out1)
        doc2.save(out2)
        out1_bytes = out1.getvalue()
        out2_bytes = out2.getvalue()

        # render pages to PNG for UI preview
        pages_out = []
        zoom = 2.0
        for p in range(max_pages):
            if p < doc1.page_count:
                left_png = render_page_to_base64(doc1[p], zoom=zoom)
            else:
                # blank white
                img = Image.new("RGB", (595, 842), color="white")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                left_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

            if p < doc2.page_count:
                right_png = render_page_to_base64(doc2[p], zoom=zoom)
            else:
                img = Image.new("RGB", (595, 842), color="white")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                right_png = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

            pages_out.append({"page": p + 1, "left": left_png, "right": right_png})

        resp = {
            "pages": pages_out,
            "pdf1_highlighted_base64": "data:application/pdf;base64," + base64.b64encode(out1_bytes).decode(),
            "pdf2_highlighted_base64": "data:application/pdf;base64," + base64.b64encode(out2_bytes).decode(),
            "left_page_count": doc1.page_count,
            "right_page_count": doc2.page_count
        }
        return resp
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ---------------------------
# UI (single file) with mode selector and better styling
# ---------------------------
@app.get("/", response_class=HTMLResponse)
def ui():
    html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Advanced PDF Diff — Red (PDF1) / Green (PDF2)</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    body { background:#0b1220; color:#e6eef8; }
    .frame { background:white; border-radius:6px; padding:8px; border:1px solid rgba(255,255,255,0.06); }
    .controls { gap:8px; display:flex; align-items:center; flex-wrap:wrap; }
    .mode-btn { cursor:pointer; padding:6px 10px; border-radius:6px; }
    .mode-btn.active { background:#263244; color:#fff; box-shadow:0 2px 6px rgba(0,0,0,0.6); }
    .note { color:#9fb0c7; font-size:13px; }
  </style>
</head>
<body class="p-6">
  <h1 class="text-2xl font-bold mb-4">Advanced PDF Diff — Highlight inside PDFs</h1>

  <div class="grid grid-cols-2 gap-4 mb-4">
    <div>
      <label class="block mb-2">PDF 1 (RED highlights will be applied)</label>
      <input id="pdf1" type="file" accept="application/pdf" class="block w-full text-black p-2" />
    </div>
    <div>
      <label class="block mb-2">PDF 2 (GREEN highlights will be applied)</label>
      <input id="pdf2" type="file" accept="application/pdf" class="block w-full text-black p-2" />
    </div>
  </div>

  <div class="controls mb-3">
    <div>
      <label class="mr-2 note">Diff mode:</label>
      <button id="mode_word" class="mode-btn active" data-mode="word">Word-level</button>
      <button id="mode_line" class="mode-btn" data-mode="line">Line/phrase</button>
      <button id="mode_char" class="mode-btn" data-mode="char">Character-level</button>
    </div>

    <div style="margin-left:24px;">
      <button id="compareBtn" class="px-4 py-2 bg-blue-600 rounded">Compare & Highlight</button>
      <span id="status" class="ml-4 note"></span>
    </div>
  </div>

  <div id="viewer" style="display:none;">
    <div class="mb-3">
      <button id="prevBtn" class="px-3 py-1 bg-gray-700 rounded">Prev</button>
      <button id="nextBtn" class="px-3 py-1 bg-gray-700 rounded">Next</button>
      <span class="ml-3">Page <span id="pageNum">1</span> / <span id="pageCount">1</span></span>
      <a id="download1" class="ml-6 note" href="#" download="pdf1_highlighted.pdf">Download PDF1 (highlighted)</a>
      <a id="download2" class="ml-4 note" href="#" download="pdf2_highlighted.pdf">Download PDF2 (highlighted)</a>
    </div>

    <div style="display:flex; gap:16px;">
      <div style="flex:1;">
        <h3 class="font-semibold mb-2">PDF 1 — RED (removed/changed)</h3>
        <div class="frame" style="height:820px; overflow:auto;">
          <img id="leftImg" src="" style="width:100%; display:block;" />
        </div>
      </div>
      <div style="flex:1;">
        <h3 class="font-semibold mb-2">PDF 2 — GREEN (added/changed)</h3>
        <div class="frame" style="height:820px; overflow:auto;">
          <img id="rightImg" src="" style="width:100%; display:block;" />
        </div>
      </div>
    </div>
  </div>

<script>
const pdf1Input = document.getElementById('pdf1');
const pdf2Input = document.getElementById('pdf2');
const compareBtn = document.getElementById('compareBtn');
const status = document.getElementById('status');
const viewer = document.getElementById('viewer');
const leftImg = document.getElementById('leftImg');
const rightImg = document.getElementById('rightImg');
const pageNum = document.getElementById('pageNum');
const pageCount = document.getElementById('pageCount');
const prevBtn = document.getElementById('prevBtn');
const nextBtn = document.getElementById('nextBtn');
const download1 = document.getElementById('download1');
const download2 = document.getElementById('download2');

let pages = [];
let cur = 0;
let pdf1_base64 = '';
let pdf2_base64 = '';
let mode = 'word';

document.querySelectorAll('.mode-btn').forEach(btn => {
  btn.addEventListener('click', (e) => {
    document.querySelectorAll('.mode-btn').forEach(x => x.classList.remove('active'));
    btn.classList.add('active');
    mode = btn.dataset.mode;
  });
});

compareBtn.addEventListener('click', async () => {
  if (!pdf1Input.files[0] || !pdf2Input.files[0]) {
    alert('Please upload both PDFs');
    return;
  }
  compareBtn.disabled = true;
  status.textContent = 'Processing... (this may take a few seconds)';
  viewer.style.display = 'none';

  const fd = new FormData();
  fd.append('pdf1', pdf1Input.files[0]);
  fd.append('pdf2', pdf2Input.files[0]);
  fd.append('mode', mode);

  try {
    const res = await fetch('/compare-and-highlight', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.error) {
      status.textContent = 'Error: ' + data.error;
      compareBtn.disabled = false;
      return;
    }
    pages = data.pages || [];
    pdf1_base64 = data.pdf1_highlighted_base64 || '';
    pdf2_base64 = data.pdf2_highlighted_base64 || '';
    download1.href = pdf1_base64;
    download2.href = pdf2_base64;
    pageCount.textContent = pages.length || 1;
    cur = 0;
    showPage(cur);
    viewer.style.display = 'block';
    status.textContent = 'Done';
  } catch (err) {
    status.textContent = 'Error: ' + err;
  } finally {
    compareBtn.disabled = false;
  }
});

function showPage(i) {
  if (!pages.length) return;
  const p = pages[i];
  leftImg.src = p.left;
  rightImg.src = p.right;
  pageNum.textContent = p.page;
}

prevBtn.onclick = () => { if (cur > 0) { cur--; showPage(cur); } };
nextBtn.onclick = () => { if (cur < pages.length - 1) { cur++; showPage(cur); } };

</script>
</body>
</html>
"""
    return HTMLResponse(content=html)


# ---------------------------
# Run server
# ---------------------------
if __name__ == "__main__":
    uvicorn.run("difference:app", host="0.0.0.0", port=8007, reload=True)
