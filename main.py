import os
import io
import google.generativeai as genai
import cv2  # Import OpenCV
import numpy as np  # Import NumPy
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import torch
from diffusers import DiffusionPipeline

# --- Configuration ---

# Load environment variables from .env file
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Check for API key
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found. Please create a .env file and add it.")

# Configure the Gemini API (for Tool 1)
genai.configure(api_key=GEMINI_API_KEY)

# --- Local Diffusion Model --
# NOTE: You need to download the model files first.
# For example, you can clone the repository:
# git lfs install
# git clone https://huggingface.co/runwayml/stable-diffusion-v1-5
# Then, update the path below to point to the downloaded model directory.
LOCAL_MODEL_PATH = "runwayml/stable-diffusion-v1-5"
LOCAL_MODEL_NAME = "Stable Diffusion v1.5"

# --- FastAPI App Initialization ---

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# --- Pydantic Model for Gemini Request ---

class TextPromptRequest(BaseModel):
    prompt: str


# Load the local diffusion model
# This will be loaded on startup. If you have memory constraints,
# you might want to load it on demand within the endpoint.
try:
    pipe = DiffusionPipeline.from_pretrained(LOCAL_MODEL_PATH, torch_dtype=torch.float16)
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
except Exception as e:
    print(f"Could not load local diffusion model: {e}")
    pipe = None

# --- API Endpoint 1: Image Generator (Gemini) ---

@app.post("/generate-image-gemini")
async def generate_gemini_image(request: TextPromptRequest):
    """
    Image Generator using Gemini API.
    """
    try:
        # Use the specific Gemini 2.5 model for image generation
        model = genai.GenerativeModel('gemini-2.5-flash-image')
        
        # We simply ask for the image in the prompt.
        response = model.generate_content(
            f"Generate a single, high-quality, photorealistic image of: {request.prompt}"
        )
        
        image_data = None
        
        # Loop through the parts to find the image data
        for part in response.parts:
            # The image data is in 'part.inline_data.data'
            if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                image_data = part.inline_data.data
                break
        
        # If no image is found, raise an error
        if not image_data:
            text_response = response.text if hasattr(response, 'text') else 'No image data found.'
            raise Exception(f"Image generation failed. Model response: {text_response}")

        # Stream the image data back as a PNG
        return StreamingResponse(io.BytesIO(image_data), media_type="image/png")

    except Exception as e:
        print(f"Error generating image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- API Endpoint 2: Image Generator (Local) ---

@app.post("/generate-image-local")
async def generate_local_image(request: TextPromptRequest):
    """
    Image Generator using a local diffusion model.
    """
    if pipe is None:
        raise HTTPException(status_code=500, detail="Local diffusion model not loaded.")

    try:
        image = pipe(request.prompt).images[0]
        
        # Convert the image to bytes
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()

        return StreamingResponse(io.BytesIO(img_byte_arr), media_type="image/png")

    except Exception as e:
        print(f"Error generating image with local model: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/local-model-name")
async def get_local_model_name():
    return {"name": LOCAL_MODEL_NAME}


# --- API Endpoint 2: OpenCV Style Filter (Massively Updated) ---

@app.post("/style-filter")
async def apply_style_filter(
    filter_type: str = Form(...),  # Get the filter type from form data
    file: UploadFile = File(...)    # Get the image file
):
    """
    Applies a powerful list of OpenCV filters to an uploaded image.
    """
    try:
        # 1. Read the image data from the upload
        image_data = await file.read()
        
        # 2. Convert the raw bytes into a NumPy array
        nparr = np.frombuffer(image_data, np.uint8)
        
        # 3. Decode the array into an OpenCV image (in BGR format)
        image_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # 4. Apply the selected OpenCV filter
        
        # --- Artistic Filters ---
        if filter_type == 'pencil_sketch':
            _gray_sketch, processed_image_cv = cv2.pencilSketch(
                image_cv, sigma_s=60, sigma_r=0.07, shade_factor=0.05
            )
        elif filter_type == 'stylization':
            processed_image_cv = cv2.stylization(image_cv, sigma_s=60, sigma_r=0.45)
        elif filter_type == 'detail_enhance':
            processed_image_cv = cv2.detailEnhance(image_cv, sigma_s=10, sigma_r=0.15)
        elif filter_type == 'edge_preserving':
            processed_image_cv = cv2.edgePreservingFilter(image_cv, flags=1, sigma_s=60, sigma_r=0.4)
        
        # --- Color & Tone Filters ---
        elif filter_type == 'grayscale':
            processed_image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        elif filter_type == 'invert':
            processed_image_cv = cv2.bitwise_not(image_cv)
        elif filter_type == 'sepia':
            kernel = np.array([
                [0.272, 0.534, 0.131],
                [0.349, 0.686, 0.168],
                [0.393, 0.769, 0.189]
            ])
            processed_image_cv = cv2.transform(image_cv, kernel)
            np.clip(processed_image_cv, 0, 255, out=processed_image_cv)
            processed_image_cv = processed_image_cv.astype(np.uint8)
        elif filter_type == 'colormap_jet':
            processed_image_cv = cv2.applyColorMap(image_cv, cv2.COLORMAP_JET)
        elif filter_type == 'colormap_hot':
            processed_image_cv = cv2.applyColorMap(image_cv, cv2.COLORMAP_HOT)
        elif filter_type == 'colormap_cool':
            processed_image_cv = cv2.applyColorMap(image_cv, cv2.COLORMAP_COOL)
        elif filter_type == 'colormap_winter':
            processed_image_cv = cv2.applyColorMap(image_cv, cv2.COLORMAP_WINTER)
        
        # --- Detail & Texture Filters ---
        elif filter_type == 'canny_edges':
            processed_image_cv = cv2.Canny(image_cv, 100, 200)
        elif filter_type == 'sharpen':
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            processed_image_cv = cv2.filter2D(image_cv, -1, kernel)
        elif filter_type == 'emboss':
            kernel = np.array([[-2, -1, 0], [-1,  1, 1], [ 0,  1, 2]])
            processed_image_cv = cv2.filter2D(image_cv, -1, kernel)
        elif filter_type == 'bilateral_blur':
            # Blurs while keeping edges sharp
            processed_image_cv = cv2.bilateralFilter(image_cv, 9, 75, 75)
        elif filter_type == 'blur':
            processed_image_cv = cv2.blur(image_cv, (10, 10))
        elif filter_type == 'median_blur':
            # Good for salt-and-pepper noise
            processed_image_cv = cv2.medianBlur(image_cv, 5)
        
        else:
            processed_image_cv = image_cv

        # 5. Handle grayscale/edge maps (which are 2D)
        if len(processed_image_cv.shape) == 2:
            processed_image_cv = cv2.cvtColor(processed_image_cv, cv2.COLOR_GRAY2BGR)

        # 6. Encode the processed NumPy array back into bytes (as a .png)
        success, buffer = cv2.imencode('.png', processed_image_cv)
        if not success:
            raise Exception("Failed to encode image with OpenCV.")

        # 7. Create an in-memory byte stream and return it
        img_buffer = io.BytesIO(buffer)
        
        return StreamingResponse(img_buffer, media_type="image/png")
    
    except Exception as e:
        print(f"Error applying OpenCV filter: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process image: {e}")


# --- Serve the Frontend ---

# Mount the 'static' directory to serve files from it
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve the index.html file at the root URL
@app.get("/")
async def read_root():
    return FileResponse('static/index.html')