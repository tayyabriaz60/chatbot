# Memaar Chat Widget

A self-contained floating chat widget for [memaar.pk](https://memaar.pk). Single file, no build step — connects to the FastAPI backend's `POST /chat` endpoint.

## Files

| File | Purpose |
|------|---------|
| `chatbot-widget.html` | Complete widget (HTML + CSS + JS) |

## 1. Test standalone (local)

1. **Start the FastAPI backend** from the project root:

   ```bash
   cd memaar-chatbot
   uvicorn chat.main:app --reload --port 8000
   ```

   Make sure ChromaDB is built (`python embeddings/build_index.py`) and `GEMINI_API_KEY` is set in `.env`.

2. **Open the widget** — double-click `widget/chatbot-widget.html` in your browser, or serve it locally:

   ```bash
   # optional: simple local server (avoids some browser file:// quirks)
   python -m http.server 5500 --directory widget
   ```

   Then visit `http://localhost:5500/chatbot-widget.html`.

3. Click the gold chat button (bottom-right), send a message, and confirm you get a reply from the API.

> `API_BASE_URL` in the HTML defaults to `http://localhost:8000`. No changes needed for local testing.

## 2. Embed on memaar.pk (WordPress / Elementor)

### Option A — Inline HTML (Elementor or theme)

Best if you want the widget to live directly on the page with no iframe.

1. Open `chatbot-widget.html` and copy **everything** inside `<body>…</body>` (the `#memaar-chat-widget-root` div and its `<script>` block).
2. In **Elementor**: add an **HTML** widget to your footer template (or a global section) and paste the code.
3. Alternatively, paste the same snippet in your child theme's `footer.php` just before `</body>`, or use a plugin like "Insert Headers and Footers".

Update `API_BASE_URL` at the top of the `<script>` block to your live backend URL before publishing.

### Option B — iframe (simplest, most isolated)

Host `chatbot-widget.html` on your backend server or a static host (e.g. Render static site, S3, or the same Render service serving the file).

Add this snippet before `</body>` on memaar.pk:

```html
<iframe
  src="https://YOUR-HOSTED-URL/chatbot-widget.html"
  title="Memaar Assistant"
  style="position:fixed;bottom:0;right:0;width:420px;height:600px;border:none;z-index:99999;background:transparent;"
  allow="clipboard-write"
></iframe>
```

Adjust width/height if needed. The iframe approach keeps WordPress/Elementor CSS from interfering with the widget, but the hosted HTML file must be publicly accessible.

## 3. Before going live

1. **Update `API_BASE_URL`** in `chatbot-widget.html` from `http://localhost:8000` to your deployed Render URL, e.g.:

   ```js
   const API_BASE_URL = "https://memaar-chatbot.onrender.com";
   ```

2. **Restrict CORS** in `chat/main.py` — replace the wildcard with only memaar.pk:

   ```python
   app.add_middleware(
       CORSMiddleware,
       allow_origins=[
           "https://memaar.pk",
           "https://www.memaar.pk",
       ],
       allow_credentials=True,
       allow_methods=["POST", "GET", "OPTIONS"],
       allow_headers=["*"],
   )
   ```

   Redeploy the backend after this change.

3. **HTTPS** — the live site must call the API over HTTPS. Ensure your Render service has a valid TLS certificate.

## API contract

```json
POST /chat
{ "session_id": "<uuid>", "message": "user text" }

→ { "reply": "bot text", "session_id": "<uuid>" }
```

Session memory is server-side and keyed by `session_id`. The widget generates a new ID on each page load (no `localStorage`).
