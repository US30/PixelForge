## PixelForge

PixelForge is a FastAPI-powered toolkit for AI image generation and classic computer-vision filters with a simple web UI. It provides:

- AI Image Generator via Google's Gemini models
- Local image generation via a Stable Diffusion pipeline
- OpenCV-based filter studio (grayscale, sepia, sharpen, edges, and more)

The app serves a minimal frontend from `static/` and exposes REST endpoints.

### Features

- **Gemini image generation**: Generate images from text prompts via the Gemini API
- **Local diffusion model**: Optionally run a Stable Diffusion pipeline locally
- **OpenCV filters**: Apply a variety of filters to uploaded images

### Project Structure

```text
main.py                 # FastAPI app and endpoints
requirements.txt        # Python dependencies
static/
  ├─ index.html         # Web UI
  ├─ app.js             # Frontend logic
  └─ style.css          # Styles
logs/
  └─ server.log         # (optional) runtime logs
```

### Prerequisites

- Python 3.10+
- (Optional) CUDA-capable GPU for faster local diffusion inference

### Setup

1) Clone and create a virtual environment

```bash
git clone <your-fork-or-this-repo-url> PixelForge
cd PixelForge
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

2) Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3) Configure environment variables

Create a `.env` file in the project root with your Gemini API key:

```bash
echo "GEMINI_API_KEY=your_key_here" > .env
```

If `GEMINI_API_KEY` is not set, the backend will raise an error at startup.

### Optional: Local Diffusion Model

The app can run a local Stable Diffusion pipeline using `diffusers`. By default, `main.py` points to `runwayml/stable-diffusion-v1-5`:

```python
LOCAL_MODEL_PATH = "runwayml/stable-diffusion-v1-5"
LOCAL_MODEL_NAME = "Stable Diffusion v1.5"
```

You can either:

- Use the Hugging Face model hub reference directly (it will download weights on first run), or
- Clone the model with Git LFS and point `LOCAL_MODEL_PATH` to the local directory:

```bash
git lfs install
git clone https://huggingface.co/runwayml/stable-diffusion-v1-5
# then update LOCAL_MODEL_PATH in main.py to the cloned folder path
```

Note: GPU is recommended. The app will choose `cuda` if available, otherwise `cpu`.

### Run

Start the FastAPI server with Uvicorn:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open the UI at:

```
http://localhost:8000/
```

Static assets are served under `/static`.

### Using the Web UI

- Select the model: **Gemini API** or **Local Model**
- Enter a prompt and click "Generate Image" to create an image
- For filters, upload an image, choose a filter, then "Apply Filter"
- Download buttons appear under results

### API Endpoints

- Generate image via Gemini

```bash
curl -X POST http://localhost:8000/generate-image-gemini \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A red panda in a tiny astronaut helmet"}' \
  --output gemini_image.png
```

- Generate image via Local Diffusion

```bash
curl -X POST http://localhost:8000/generate-image-local \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A watercolor landscape with mountains at sunrise"}' \
  --output local_image.png
```

- Apply OpenCV filter (multipart form)

```bash
curl -X POST http://localhost:8000/style-filter \
  -F "file=@/path/to/your_image.jpg" \
  -F "filter_type=sharpen" \
  --output filtered.png
```

- Get local model name

```bash
curl http://localhost:8000/local-model-name
```

### Supported Filters

- Artistic: `pencil_sketch`, `stylization`, `detail_enhance`, `edge_preserving`
- Color & Tone: `grayscale`, `invert`, `sepia`, `colormap_jet`, `colormap_hot`, `colormap_cool`, `colormap_winter`
- Detail & Texture: `canny_edges`, `sharpen`, `emboss`, `bilateral_blur`, `median_blur`, `blur`

### Troubleshooting

- Missing key: Ensure `.env` contains `GEMINI_API_KEY`
- Slow/Out-of-memory with local model: prefer GPU, reduce resolution, or use Gemini path
- OpenCV encoding errors: verify the uploaded file is a valid image

### Development

- Code entrypoint: `main.py`
- Frontend: `static/index.html`, `static/app.js`, `static/style.css`
- Logs (optional): `logs/server.log`

### License

Add your preferred license here (e.g., MIT) if applicable.


