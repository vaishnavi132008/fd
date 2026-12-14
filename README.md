# FOODORA — Gemini LLM + RAG

This package combines the supplied FOODORA frontend with a FastAPI backend using Gemini generation, Gemini embeddings, and ChromaDB retrieval.

## Frontend preservation
The supplied `index.html`, `style.css`, `script.js`, and `chatbot.css` are copied without edits. `chatbot.js` is the only frontend file replaced: it keeps the existing floating assistant UI concept and connects it to `/api/chat`. The assistant also has a PDF export action.

## RAG knowledge source
`knowledge/FOODORA_Knowledge_Base.pdf` was created from the menu, restaurant, offer, checkout, FAQ, and demo-feature details present in the uploaded FOODORA frontend. The KCET library PDF in the supplied RAG ZIP is unrelated to FOODORA and is intentionally not used.

## Local setup (Windows PowerShell)

1. Install Python 3.11 or newer.
2. Extract this ZIP and open PowerShell in the extracted `FOODORA_Gemini_RAG` folder.
3. Create a virtual environment and install dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

4. Create your `.env` from the template:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

5. Paste a NEW Gemini API key into `GEMINI_API_KEY` in `.env`.
6. Start the app:

   ```powershell
   uvicorn backend.main:app --reload
   ```

7. Open `http://127.0.0.1:8000`. API health: `http://127.0.0.1:8000/api/health`.

The first startup reads the FOODORA PDF, creates chunks, embeds them using `gemini-embedding-001`, and stores vectors in ChromaDB. Later starts reuse stored vectors when the chunk count is unchanged.

## Render deployment

1. Push the extracted project contents to a new GitHub repository.
2. Do NOT upload `.env`. It is ignored by `.gitignore`.
3. In Render, create a Blueprint from the repository (or create a Python web service manually).
4. The included `render.yaml` configures the web service, health check, and persistent disk.
5. In Render Environment, add `GEMINI_API_KEY` with your NEW key.
6. Deploy and open the service URL. The frontend and API are served from the same origin.

The persistent disk is configured because ChromaDB stores embeddings locally. Render disk availability/pricing depends on the selected plan; check the current Render dashboard before deploying.

## API

- `GET /api/health` — backend and RAG readiness.
- `POST /api/chat` — JSON body: `{"message":"What vegetarian dishes are available?"}`.
- `POST /api/chat/pdf` — JSON body: `{"messages":[{"role":"user","content":"..."}]}`; returns a PDF conversation transcript.

The chat response contains `reply`, `thread_id`, and `sources`.

## Important security note

The RAG ZIP uploaded for integration contained a populated `.env` file with a Gemini API key. That file is deliberately excluded from this project. Treat the uploaded key as exposed: revoke/delete it in Google AI Studio and create a new key. Add only the new key to local `.env` or Render Environment Variables. Never commit `.env` to GitHub.

## Notes / limitations

- The supplied FOODORA frontend is a demo prototype. Login, checkout, payment, tracking, order data, and admin metrics are not connected to real production services.
- The RAG assistant answers from the included FOODORA knowledge PDF and returns `Information Not Found` when retrieved context is unavailable.
- Gemini model availability and quota depend on the Google AI Studio project and current API access. The configured model names match the supplied RAG project.
