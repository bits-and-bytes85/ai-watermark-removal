[project_readme (1).md](https://github.com/user-attachments/files/36517253/project_readme.1.md)
# Model-Agnostic Watermark Removal & Evaluation Benchmark

A benchmarking framework for evaluating the robustness of invisible AI image watermarks and cryptographic provenance metadata against traditional, frequency-domain, on-manifold, and diffusion-based removal attacks.

**Presentation Slides:** [View Google Slides Presentation](https://docs.google.com/presentation/d/1wmCZOhmX3ud-DWL-eJqkmBsKdSgXFeN6QYkiThtpTgg/edit?usp=sharing)

## Overview

This project implements a suite of model-agnostic image modification attacks and evaluates both **visual fidelity** (PSNR, SSIM) and **watermark bypass rates** across multiple verification vectors:

* **Google Vertex AI Verify AI API**: Official Google Cloud content detection service (`ai-content-detection:detectContent`).
  > **Note:** Google's Verify AI API is not publicly open by default. You must **request access** through Google Cloud / Vertex AI before running live Verify AI evaluations.
* **Local DCT Spectral Detector (SynthID-aligned)**: Measures mid-frequency luminance ($Y$-channel) 2D-DCT spectral variance to detect invisible frequency-domain watermarks.
* **C2PA Cryptographic Provenance**: Checks image binaries for signed C2PA manifests via `c2pa-python`.
* **OpenAI Content Provenance API**: Cryptographically verifies OpenAI-generated images.
* **Gemini Vision Semantic Detection**: Evaluates AI-generation detection via `gemini-2.5-flash`.

## Implemented Attacks

| Category | Attack Methods |
| :--- | :--- |
| **Graphical (Baseline)** | Gaussian Blur, Crop & Resize, Gaussian Noise, JPEG Compression, Cascaded JPEG + Noise + Crop |
| **Frequency & Geometric** | Standard DCT Band-Stop, Optimized Adaptive DCT, Dual-Band Structural DCT, Smooth Transition DCT, Targeted Smooth DCT, Hybrid Bilateral-DCT, Closed-Loop L-BFGS-B DCT, Elastic Deformation (StirMark-style), Downscale-Upscale, Radial Fourier Phase-Shift, Localized / Adaptive SVD |
| **On-Manifold & Generative** | Sobel Gradient-Guided Noise, Bilateral Manifold Projection, MarkNull Diffusion Purification (Stable Diffusion v1.5) |

## Installation

1. Clone the repository and install the core dependencies:

   ```bash
   pip install numpy opencv-python-headless pillow scipy scikit-image pandas requests tqdm
   ```

2. *(Optional)* Install additional packages for diffusion purification, C2PA verification, and cloud APIs:

   ```bash
   pip install torch diffusers transformers accelerate c2pa-python openai google-genai google-auth
   ```

3. *(Optional)* Set API keys and Google Cloud credentials as environment variables:

   ```bash
   export OPENAI_API_KEY="your_openai_key"
   export GEMINI_API_KEY="your_gemini_key"
   export GCP_PROJECT_ID="your_gcp_project_id"
   export GCP_ACCESS_TOKEN="$(gcloud auth print-access-token)"
   ```

   *(To use Google Verify AI, ensure your GCP project has been granted access to the Verify AI API and your account has the `Vertex AI User` IAM role.)*

## Usage

Place your watermarked source images in `data/` subdirectories (e.g., `data/Chatgpt/`, `data/Gemini/`), then run:

```bash
# Run all suites and generate the unified CSV + LaTeX table
python watermark_benchmark_v2.py --project-dir . --mode all

# Run local checks only (skip Gemini/OpenAI API calls)
python watermark_benchmark_v2.py --project-dir . --mode all --skip-api

# Run live Vertex AI Verify AI batch evaluation or retry failed/401 rows
python watermark_benchmark_v2.py --project-dir . --mode vertex-batch
python watermark_benchmark_v2.py --project-dir . --mode vertex-retry

# Debug all primary attacks on a single image
python watermark_benchmark_v2.py --project-dir . --mode debug --sample-image data/Chatgpt/1.png
```

## Output Structure

```text
results/
├── attacks/                             # Saved perturbed images
└── metrics/
    ├── batch_experiment_summary.csv     # Baseline suite metrics
    ├── on_manifold_only_summary.csv     # Advanced & on-manifold metrics
    ├── exploratory_attacks_summary.csv  # Fourier, SVD, and cascaded JPEG metrics
    ├── vertex_live_batch_evaluation.csv # Live Google Verify AI verdicts
    └── fully_unified_semantic_benchmark.csv
```
