# Sketch2Image – Sketch-Guided Image Generation

A generative AI tool that turns rough line sketches into detailed images. It uses an SDXL-architecture diffusion model guided by a **T2I-Adapter sketch model**, so the generated image keeps the layout and shapes of the drawing.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Highlights

- Upload a sketch, describe the scene in a prompt, pick a style and generate.
- Adds sketch control to SDXL through a **lightweight T2I-Adapter**, with **no retraining of the base model**.
- Four built-in style presets: **Cyberpunk / Sci-Fi**, **Wong Kar-wai (Cinematic)**, **Anime / Studio Ghibli** and **Realistic / Architecture**.
- Two adjustable controls: **Prompt Force** (guidance scale) and **Sketch Force** (how strongly the sketch constrains the output).
- Memory optimisations (fp16, CPU offload, VAE slicing and tiling) so it runs on a free Colab T4 GPU.

---

## How It Works

```
Sketch upload
   │
   ▼
Pre-processing: resize to 1024 px (long side, LANCZOS) ──► grayscale ──► invert
   │
   ▼
T2I-Adapter (TencentARC/t2i-adapter-sketch-sdxl-1.0) extracts sketch guidance
   │
   ▼
StableDiffusionXLAdapterPipeline
   • base model: segmind/SSD-1B (distilled SDXL)
   • VAE: madebyollin/sdxl-vae-fp16-fix
   • scheduler: Euler Ancestral, 45 inference steps
   • prompt + style preset + negative prompt
   │
   ▼
Generated image
```

---

## Tech Stack

Python · PyTorch · Hugging Face Diffusers · Transformers · Accelerate · OpenCV · Pillow · NumPy · ipywidgets · Google Colab (GPU)

| Component | Model |
|-----------|-------|
| Sketch adapter | `TencentARC/t2i-adapter-sketch-sdxl-1.0` |
| Base diffusion model | `segmind/SSD-1B` |
| VAE | `madebyollin/sdxl-vae-fp16-fix` |
| Scheduler | `EulerAncestralDiscreteScheduler` |

---

## Repository Structure

| File | Purpose |
|------|---------|
| `PROJECTSKECH2IMGCODE.ipynb` | Clean notebook: setup, image processing and the interactive UI |
| `PROJECTSKECH2IMG.ipynb` | Same pipeline code, saved with run outputs |

Each notebook has three sections: **Setup** (load the adapter, VAE and pipeline), **Image Processing** (the `process_sketch` function) and **UI Interface** (ipywidgets controls).

---

## Getting Started

1. Open `PROJECTSKECH2IMGCODE.ipynb` in **Google Colab** and switch to a **GPU runtime** (Runtime → Change runtime type → T4 GPU).
2. Run the **Setup** cell. It installs the dependencies and downloads the models:
   ```bash
   pip install diffusers transformers accelerate opencv-python
   ```
3. Run the **Image Processing** and **UI Interface** cells.
4. In the interface:
   - upload a sketch (dark lines on a light background works best);
   - write a prompt describing the scene;
   - choose a style;
   - optionally open **Settings** to change Prompt Force (1–15, default 7.5), Sketch Force (0–2, default 0.7) and the negative prompt;
   - click **Generate**.

### Tips

- Raise **Sketch Force** if the output drifts from your drawing; lower it to give the model more freedom.
- Guidance values between 5 and 7.5 usually give the best balance between prompt and image quality.
- To try a different SDXL base model, change the model ID passed to `StableDiffusionXLAdapterPipeline.from_pretrained(...)` in the Setup cell.

---

## Results

- Generates detailed images that follow the composition of rough sketches.
- Sketch control is added through an adapter only, so the base model is never retrained.
