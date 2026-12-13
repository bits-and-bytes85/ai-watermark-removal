# Watermark Removal & Multi-Vector Evaluation Benchmark

A benchmarking framework for evaluating the robustness of invisible AI image watermarks and cryptographic provenance metadata against traditional, frequency-domain, on-manifold, and diffusion-based removal attacks.

## Overview

This project implements a suite of image modification attacks and evaluates both **visual fidelity** (PSNR, SSIM) and **watermark bypass rates** across multiple verification vectors:

- **Local DCT Spectral Detector (SynthID-aligned)**: Measures mid-frequency luminance ($Y$-channel) DCT spectral variance to detect invisible frequency-domain watermarks.
- **C2PA Cryptographic Provenance**: Checks image binaries for signed C2PA manifests via `c2pa-python`.
- **OpenAI Content Provenance API**: Cryptographically verifies OpenAI-generated images.
- **Gemini Vision Semantic Detection**: Evaluates AI-generation detection via `gemini-2.5-flash`.

## Implemented Attacks

| Category | Attack Methods |
| :--- | :--- |
| **Graphical (Baseline)** | Gaussian Blur, Crop & Resize, Gaussian Noise, JPEG Compression |
| **Advanced / Geometric** | Standard DCT Band-Stop, Elastic Deformation (StirMark-style), Downscale-Upscale |
| **On-Manifold** | Sobel Gradient-Guided Noise, Bilateral Manifold Projection |
| **Optimized DCT** | Adaptive Mid-Frequency Filter, Bilateral-Adaptive DCT, Dual-Band Structural DCT, Smooth Transition DCT, Targeted Smooth DCT |
| **Diffusion Purification** | MarkNull-style Stable Diffusion Img2Img latent purification |

## Installation

1. Clone the repository and install the core dependencies:
   ```bash
   pip install numpy opencv-python-headless pillow scipy scikit-image pandas matplotlib seaborn tqdm torch
   ```

2. *(Optional)* Install additional packages for diffusion purification, C2PA verification, and cloud APIs:
   ```bash
   pip install diffusers transformers accelerate c2pa-python openai google-genai
   ```

3. *(Optional)* Set API keys as environment variables if running with `--use-apis`:
   ```bash
   export OPENAI_API_KEY="your_openai_key"
   export GEMINI_API_KEY="your_gemini_key"
   ```

## Usage

Place your watermarked source images in `data/` subdirectories (e.g., `data/openai/`, `data/synthid/`), then run:

```bash
python watermark_benchmark.py \
  --data-dirs data/openai data/synthid \
  --output-dir results
```

### Optional Flags

- `--include-diffusion`: Runs the Stable Diffusion v1.5 (`MarkNullPurification`) attack (GPU recommended).
- `--use-apis`: Enables OpenAI and Gemini API verification calls.
- `--sample-image path/to/image.png`: Generates a $2 \times 3$ visual comparison plate (`results/metrics/visual_comparison_plate.png`).
- `--latex`: Prints the aggregated benchmark table formatted for LaTeX.

## Output Structure

```text
results/
├── attacks/                             # Saved perturbed images
└── metrics/
    ├── benchmark_results.csv            # Per-image raw evaluation metrics
    ├── unified_summary.csv              # Aggregated PSNR, SSIM, and bypass rates
    ├── multi_vector_bypass_comparison.png
    └── visual_comparison_plate.png
```
