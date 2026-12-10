# CardioLens — free demo deployment (Render)

This deployment keeps the existing application in one service:

- FastAPI serves the existing frontend from `static/`.
- The same FastAPI process handles ZIP/ECG uploads, CPU PyTorch inference, XAI and PDF reports.
- No Vercel frontend or cross-origin API configuration is needed.

## Important scope of this demo

The supplied project archive includes the trained checkpoint but does **not** include the PTB-XL ECG cache files `data/ptbxl_v101_ecg100_complet.npy` and `data/ptbxl_v101_ids_complet.npy`. Therefore, the built-in PTB-XL dataset browser will have no records on this deployment. The individual upload workflow (ZIP patient package, WFDB pair, NPY or CSV) is the intended demo path.

The app keeps up to 24 recent analyses and their patient photos in process memory. They are not persisted to a database or disk and can disappear when Render restarts, redeploys or spins down the service. A single Uvicorn worker is configured so an analysis and its PDF/image endpoints stay in the same process.

## Before deploying

1. Create a **private** GitHub repository for this project.
2. Upload the contents of this folder to the repository root. Do not upload real patient ZIPs, `.venv`, caches, or local test data.
3. Connect the GitHub repository to Render.
4. In Render, choose **New → Blueprint** and select the repository. Render will read `render.yaml`.
   - If you prefer manual setup, create a **Web Service** with Python runtime, build command `pip install --upgrade pip && pip install -r requirements-render.txt`, and start command `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`. Select the **Free** instance.
5. Wait for the build and deploy to finish. Open the generated `https://<service-name>.onrender.com` URL.

The `requirements-render.txt` file installs the CPU-only PyTorch wheel to avoid pulling GPU/CUDA packages into this CPU demo.

## Free-tier behaviour

Render Free web services have 512 MB RAM and 0.1 CPU, spin down after 15 minutes without inbound traffic, and take about a minute to wake up. The workspace receives 750 free instance-hours per month. The filesystem is ephemeral. These limits are suitable for a low-traffic project demonstration, not a production service. Keep one worker and expect the first visit after inactivity to be slow.

The model is small and runs on CPU, but actual memory and latency must be checked on the deployed instance. If Render reports an out-of-memory restart or inference is too slow, the free instance is not sufficient for that workload.

## Privacy and access

The Render URL is public. This project version has no user login or access-control layer. Anyone who can reach the URL can open the app and submit files. The server temporarily retains recent analysis data, patient metadata and photos in process memory; random analysis IDs are not a substitute for authentication.

**Use synthetic or fully anonymized demonstration ECGs only. Do not upload identifiable patient data or real medical records to this public demo.** Before using real patient data, add authentication, authorization, appropriate retention controls and a secure deployment designed for that data.

Keep the GitHub repository private if you do not want the source code and model checkpoint to be public. The deployed website itself remains publicly accessible.

## Local validation

Run the project's tests before pushing:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The Render-specific dependency file omits pytest because it is not needed at runtime.
