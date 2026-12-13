# CivicPulse React frontend

This is a standalone React + Vite + Tailwind frontend for the CivicPulse ML project. It is provided as source files only; it does not replace or package the existing Python/Streamlit project.

## Run

```bash
npm install
cp .env.example .env
npm run dev
```

Open the local Vite URL shown in the terminal (normally http://localhost:5173).

For local development, the API defaults to `http://localhost:8000/api`. For a deployed frontend, configure `VITE_API_BASE_URL` to the Render service URL **including `/api`**, for example `https://your-service.onrender.com/api`.

## Deployment

1. In Vercel, set `VITE_API_BASE_URL` to the full Render API URL ending in `/api`. Vite embeds this value at build time, so redeploy after changing it.
2. In Render, set `CORS_ORIGINS` to the exact Vercel site origin(s), comma-separated and without a trailing slash. Include the production domain and any preview domain you use, for example `https://your-site.vercel.app`.
3. Check `https://your-service.onrender.com/api/health` for API status and `https://your-service.onrender.com/docs` for the endpoint list.

If the frontend reports that its backend URL is not configured, the Vercel `VITE_API_BASE_URL` value is missing from that deployment. If the browser console reports a CORS error, the Vercel origin is missing or incorrect in Render's `CORS_ORIGINS`.
