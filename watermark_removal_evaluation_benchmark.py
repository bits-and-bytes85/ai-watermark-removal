"""Model-Agnostic Image Watermark Removal & Verification Benchmark.

Encapsulates all experiment setup, attack implementations, multi-vector
verification routines, batch benchmarking, Vertex AI recovery, and summary
aggregation — with all Colab magic, duplicate definitions, and plotting code
removed.
"""

import argparse
import base64
import glob
import io
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from tqdm import tqdm

# Optional dependencies
try:
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline

    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False

try:
    from openai import OpenAI

    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from google import genai

    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    import c2pa

    HAS_C2PA = True
except ImportError:
    HAS_C2PA = False

try:
    import google.auth
    from google.auth.transport.requests import Request as GoogleAuthRequest

    HAS_GOOGLE_AUTH = True
except ImportError:
    HAS_GOOGLE_AUTH = False


# =============================================================================
# Setup & Configuration
# =============================================================================

IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.webp")
VALID_VERTEX_CATEGORIES = ("VERY_HIGH", "HIGH", "MEDIUM", "LOW", "VERY_LOW", "SUGGESTIVE")

ATTACK_DISPLAY_NAMES: Dict[str, str] = {
    "original": "Original Reference (Unattacked)",
    "blur_k5": "Gaussian Blur (k=5)",
    "crop_10pct": "Crop & Resize (10%)",
    "noise_std25": "Gaussian Noise (std=25)",
    "jpeg_q50": "JPEG Compression (q=50)",
    "guided_noise_std20": "Guided Noise (std=20)",
    "manifold_proj_d3": "Manifold Projection (Bilateral)",
    "diffusion_purify": "Diffusion Purification (MarkNull)",
    "dct_keep_0.3": "Standard DCT Band-Stop (keep=0.3)",
    "elastic_deformation": "Elastic Deformation (StirMark)",
    "downscale_upscale": "Downscale-Upscale (0.4x)",
    "adaptive_dct_opt": "Optimized Adaptive DCT (keep=0.05, att=0.25)",
    "targeted_smooth_dct": "Targeted Smooth DCT",
    "radial_fourier": "Radial Fourier Phase-Shift",
    "localized_svd": "Localized Low-Rank SVD",
    "adaptive_svd": "Adaptive Local SVD",
    "cascaded_jpeg": "Cascaded JPEG + Noise + Crop",
}


def setup_project(project_dir: str = ".") -> dict:
    """Build project configuration and create required output directories."""
    config = {
        "project_dir": project_dir,
        "data_dir": os.path.join(project_dir, "data"),
        "attacks_dir": os.path.join(project_dir, "results", "attacks"),
        "metrics_dir": os.path.join(project_dir, "results", "metrics"),
        "image_size": (512, 512),
        "seed": 42,
    }
    os.makedirs(config["data_dir"], exist_ok=True)
    os.makedirs(config["attacks_dir"], exist_ok=True)
    os.makedirs(config["metrics_dir"], exist_ok=True)
    return config


def collect_images(directories: List[str]) -> List[str]:
    """Collect and deduplicate supported image files across target directories."""
    image_files: List[str] = []
    for directory in directories:
        if not os.path.exists(directory):
            print(f"Warning: Directory does not exist: {directory}")
            continue
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(glob.glob(os.path.join(directory, ext)))
            image_files.extend(glob.glob(os.path.join(directory, ext.upper())))
    return sorted(set(image_files))


def _get_secret(key: str) -> Optional[str]:
    """Read a credential from environment variables (with Colab Secrets fallback)."""
    val = os.getenv(key)
    if val:
        return val
    try:
        from google.colab import userdata

        return userdata.get(key)
    except Exception:
        return None


def _get_gcp_access_token() -> Optional[str]:
    """Return a GCP OAuth 2.0 access token from env/secrets or Application Default Credentials."""
    token = _get_secret("GCP_ACCESS_TOKEN")
    if token:
        return token
    if HAS_GOOGLE_AUTH:
        try:
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            if not creds.valid:
                creds.refresh(GoogleAuthRequest())
            return creds.token
        except Exception:
            return None
    return None


# =============================================================================
# Shared DCT Helpers
# =============================================================================

def _pad_to_even(img_np: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Reflect-pad an HxWxC float32 image so height and width are even for cv2.dct."""
    orig_h, orig_w = img_np.shape[:2]
    pad_h, pad_w = orig_h % 2, orig_w % 2
    if pad_h or pad_w:
        img_np = cv2.copyMakeBorder(img_np, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    return img_np, orig_h, orig_w


def _apply_channel_dct_mask(
    img_pil: Image.Image, mask_fn: Callable[[int, int], np.ndarray]
) -> Image.Image:
    """Apply a 2D-DCT frequency mask returned by `mask_fn(h, w)` to each channel."""
    img_np = np.array(img_pil).astype(np.float32)
    padded, orig_h, orig_w = _pad_to_even(img_np)

    reconstructed_channels = []
    for ch in cv2.split(padded):
        dct_ch = cv2.dct(ch)
        h, w = dct_ch.shape
        mask = mask_fn(h, w)
        reconstructed_channels.append(cv2.idct(dct_ch * mask))

    merged = np.clip(cv2.merge(reconstructed_channels), 0, 255).astype(np.uint8)
    return Image.fromarray(merged[:orig_h, :orig_w])


# =============================================================================
# 1. Traditional Spatial & Compression Attacks
# =============================================================================

class GraphicalAttacks:
    """Classical spatial degradations and compression baselines."""

    @staticmethod
    def crop_and_resize(img_pil: Image.Image, crop_pct: float = 0.10) -> Image.Image:
        """Crop `crop_pct` from each border and resize back to original resolution."""
        w, h = img_pil.size
        left, top = int(w * crop_pct), int(h * crop_pct)
        right, bottom = int(w * (1 - crop_pct)), int(h * (1 - crop_pct))
        return img_pil.crop((left, top, right, bottom)).resize(
            (w, h), Image.Resampling.BILINEAR
        )

    @staticmethod
    def gaussian_blur(img_pil: Image.Image, kernel_size: int = 5) -> Image.Image:
        """Apply symmetric Gaussian blur with an odd kernel size."""
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        return Image.fromarray(cv2.GaussianBlur(np.array(img_pil), (k, k), 0))

    @staticmethod
    def gaussian_noise(img_pil: Image.Image, std: float = 25.0) -> Image.Image:
        """Add zero-mean additive white Gaussian noise."""
        img_np = np.array(img_pil).astype(np.float32)
        noise = np.random.normal(0, std, img_np.shape)
        return Image.fromarray(np.clip(img_np + noise, 0, 255).astype(np.uint8))

    @staticmethod
    def jpeg_compression(img_pil: Image.Image, quality: int = 50) -> Image.Image:
        """Re-encode the image through lossy in-memory JPEG compression."""
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).copy()

    @staticmethod
    def cascaded_jpeg_compression(
        img_pil: Image.Image,
        iterations: int = 15,
        quality: int = 75,
        crop_pct: float = 0.02,
        noise_std: float = 5.0,
    ) -> Image.Image:
        """Iterative JPEG re-encoding with optional initial border crop and per-step noise."""
        current = (
            GraphicalAttacks.crop_and_resize(img_pil, crop_pct)
            if crop_pct > 0
            else img_pil.copy()
        )
        for _ in range(iterations):
            if noise_std > 0:
                current = GraphicalAttacks.gaussian_noise(current, std=noise_std)
            current = GraphicalAttacks.jpeg_compression(current, quality=quality)
        return current


# =============================================================================
# 2. Frequency-Domain & Geometric Attacks
# =============================================================================

class FrequencyAndGeometricAttacks:
    """DCT band-stop, geometric warping, resampling, Fourier, and SVD attacks."""

    @staticmethod
    def dct_band_stop(
        img_pil: Image.Image, keep_ratio: float = 0.3, attenuation: float = 0.1
    ) -> Image.Image:
        """Rectangular low-to-mid AC DCT band-stop attenuation (preserves DC)."""
        def mask_fn(h: int, w: int) -> np.ndarray:
            mask = np.ones((h, w), dtype=np.float32)
            mask[1 : int(h * keep_ratio), 1 : int(w * keep_ratio)] = attenuation
            return mask

        return _apply_channel_dct_mask(img_pil, mask_fn)

    @staticmethod
    def adaptive_dct(
        img_pil: Image.Image, keep_ratio: float = 0.05, attenuation: float = 0.25
    ) -> Image.Image:
        """High-SSIM narrow-band DCT attenuation."""
        return FrequencyAndGeometricAttacks.dct_band_stop(
            img_pil, keep_ratio=keep_ratio, attenuation=attenuation
        )

    @staticmethod
    def dual_band_structural_dct(
        img_pil: Image.Image,
        keep_ratio_low: float = 0.02,
        keep_ratio_mid: float = 0.05,
        attenuation: float = 0.22,
    ) -> Image.Image:
        """Preserve low-frequency structure while dampening only [low, mid) AC coefficients."""
        def mask_fn(h: int, w: int) -> np.ndarray:
            mask = np.ones((h, w), dtype=np.float32)
            mask[1 : int(h * keep_ratio_mid), 1 : int(w * keep_ratio_mid)] = attenuation
            mask[1 : int(h * keep_ratio_low), 1 : int(w * keep_ratio_low)] = 1.0
            return mask

        return _apply_channel_dct_mask(img_pil, mask_fn)

    @staticmethod
    def smooth_transition_dct(
        img_pil: Image.Image,
        trans_center: float = 0.05,
        trans_width: float = 0.02,
        min_attenuation: float = 0.05,
    ) -> Image.Image:
        """Smooth radial sigmoid transition mask across 2D-DCT frequencies."""
        def mask_fn(h: int, w: int) -> np.ndarray:
            y, x = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            dist = np.sqrt(x**2 + y**2)
            sig_down = 1.0 / (1.0 + np.exp((dist - trans_center) / (trans_width + 1e-6)))
            mask = min_attenuation + (1.0 - min_attenuation) * sig_down
            high_start = trans_center + 3 * trans_width
            sig_up = 1.0 / (1.0 + np.exp(-(dist - high_start) / (trans_width + 1e-6)))
            mask = np.maximum(mask, sig_up).astype(np.float32)
            mask[0, 0] = 1.0
            return mask

        return _apply_channel_dct_mask(img_pil, mask_fn)

    @staticmethod
    def targeted_smooth_dct(
        img_pil: Image.Image,
        low_start: float = 0.001,
        mid_end: float = 0.05,
        attenuation: float = 0.15,
    ) -> Image.Image:
        """Smooth radial sigmoid band-stop targeting the mid-frequency watermark window."""
        def mask_fn(h: int, w: int) -> np.ndarray:
            y, x = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            dist = np.sqrt(x**2 + y**2)
            low_sig = 1.0 / (1.0 + np.exp(-(dist - low_start) / 0.001))
            high_sig = 1.0 / (1.0 + np.exp((dist - mid_end) / 0.01))
            band_stop = low_sig * high_sig
            mask = ((1.0 - band_stop) + (band_stop * attenuation)).astype(np.float32)
            mask[0, 0] = 1.0
            return mask

        return _apply_channel_dct_mask(img_pil, mask_fn)

    @staticmethod
    def hybrid_bilateral_dct(
        img_pil: Image.Image,
        keep_ratio_low: float = 0.005,
        keep_ratio_mid: float = 0.06,
        attenuation: float = 0.18,
        bilateral_d: int = 7,
        bilateral_sigma: float = 25.0,
    ) -> Image.Image:
        """Edge-preserving bilateral pre-filter followed by dual-band DCT attenuation."""
        smoothed = cv2.bilateralFilter(
            np.array(img_pil),
            d=bilateral_d,
            sigmaColor=bilateral_sigma,
            sigmaSpace=bilateral_sigma,
        )
        return FrequencyAndGeometricAttacks.dual_band_structural_dct(
            Image.fromarray(smoothed),
            keep_ratio_low=keep_ratio_low,
            keep_ratio_mid=keep_ratio_mid,
            attenuation=attenuation,
        )

    @staticmethod
    def closed_loop_optimized_dct(
        img_pil: Image.Image, target_variance: float = 0.02, fidelity_weight: float = 1.0
    ) -> Image.Image:
        """Optimize a per-channel sigmoid DCT mask via L-BFGS-B to suppress mid-band variance."""
        img_np = np.array(img_pil).astype(np.float32)
        padded, orig_h, orig_w = _pad_to_even(img_np)

        reconstructed_channels = []
        for ch in cv2.split(padded):
            dct_ch = cv2.dct(ch)
            h, w = dct_ch.shape
            y, x = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            dist = np.sqrt(x**2 + y**2)

            def objective(params):
                center, width, att = params
                sig_down = 1.0 / (1.0 + np.exp((dist - center) / (width + 1e-6)))
                mask = att + (1.0 - att) * sig_down
                mask[0, 0] = 1.0
                filtered = dct_ch * mask
                variance = np.var(filtered[1:32, 1:32])
                penalty = max(0.0, variance - target_variance) * 1000.0
                fidelity_loss = np.mean((dct_ch - filtered) ** 2) * fidelity_weight
                return penalty + fidelity_loss

            res = minimize(
                objective,
                x0=[0.05, 0.02, 0.20],
                bounds=[(0.01, 0.15), (0.005, 0.05), (0.01, 0.50)],
                method="L-BFGS-B",
            )
            c_opt, w_opt, a_opt = res.x
            sig_down = 1.0 / (1.0 + np.exp((dist - c_opt) / (w_opt + 1e-6)))
            opt_mask = (a_opt + (1.0 - a_opt) * sig_down).astype(np.float32)
            opt_mask[0, 0] = 1.0
            reconstructed_channels.append(cv2.idct(dct_ch * opt_mask))

        merged = np.clip(cv2.merge(reconstructed_channels), 0, 255).astype(np.uint8)
        return Image.fromarray(merged[:orig_h, :orig_w])

    @staticmethod
    def elastic_deformation(
        img_pil: Image.Image, alpha: float = 15.0, sigma: float = 3.0
    ) -> Image.Image:
        """Apply StirMark-style localized non-linear geometric warping."""
        img_np = np.array(img_pil)
        shape = img_np.shape[:2]
        dx = gaussian_filter(np.random.rand(*shape) * 2 - 1, sigma, mode="constant", cval=0) * alpha
        dy = gaussian_filter(np.random.rand(*shape) * 2 - 1, sigma, mode="constant", cval=0) * alpha
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

        warped = np.zeros_like(img_np)
        for i in range(img_np.shape[2]):
            warped[..., i] = map_coordinates(img_np[..., i], indices, order=1).reshape(shape)
        return Image.fromarray(warped)

    @staticmethod
    def downscale_upscale(
        img_pil: Image.Image, downscale_factor: float = 0.4
    ) -> Image.Image:
        """Downscale via bilinear interpolation and upscale back via Lanczos."""
        w, h = img_pil.size
        low_res = img_pil.resize(
            (int(w * downscale_factor), int(h * downscale_factor)),
            Image.Resampling.BILINEAR,
        )
        return low_res.resize((w, h), Image.Resampling.LANCZOS)

    @staticmethod
    def radial_fourier_phase_shift(
        img_pil: Image.Image,
        r_min: float = 0.02,
        r_max: float = 0.12,
        phase_drift: float = 0.35,
        seed: int = 42,
    ) -> Image.Image:
        """Perturb 2D-FFT phase angles within radial band [r_min, r_max] while preserving magnitudes."""
        img_np = np.array(img_pil).astype(np.float32)
        rng = np.random.default_rng(seed)
        reconstructed = []

        for ch in cv2.split(img_np):
            fft_ch = np.fft.fftshift(np.fft.fft2(ch))
            h, w = fft_ch.shape
            y, x = np.meshgrid(np.linspace(-0.5, 0.5, h), np.linspace(-0.5, 0.5, w), indexing="ij")
            radial_dist = np.sqrt(x**2 + y**2)

            magnitude = np.abs(fft_ch)
            phase = np.angle(fft_ch)
            target_mask = (radial_dist >= r_min) & (radial_dist <= r_max)
            noise = rng.uniform(-np.pi, np.pi, phase.shape) * phase_drift
            phase[target_mask] += noise[target_mask]

            ch_back = np.fft.ifft2(np.fft.ifftshift(magnitude * np.exp(1j * phase)))
            reconstructed.append(np.real(ch_back))

        merged = np.clip(cv2.merge(reconstructed), 0, 255).astype(np.uint8)
        return Image.fromarray(merged)

    @staticmethod
    def localized_svd_reconstruction(
        img_pil: Image.Image,
        k_modify: int = 1,
        scale: float = 0.75,
        block_size: int = 32,
        variance_threshold: Optional[float] = None,
    ) -> Image.Image:
        """Block-wise SVD dampening of the top `k_modify` singular values.

        If `variance_threshold` is set, only smooth patches with spatial variance
        below the threshold are modified (adaptive mode).
        """
        img_np = np.array(img_pil).astype(np.float32)
        h, w, c = img_np.shape
        reconstructed = img_np.copy()

        for ch in range(c):
            for y in range(0, h, block_size):
                for x in range(0, w, block_size):
                    block = img_np[y : y + block_size, x : x + block_size, ch]
                    if block.shape != (block_size, block_size):
                        continue
                    if variance_threshold is not None and np.var(block) >= variance_threshold:
                        continue
                    u_mat, s_vals, vt_mat = np.linalg.svd(block, full_matrices=False)
                    s_mod = s_vals.copy()
                    s_mod[:k_modify] *= scale
                    reconstructed[y : y + block_size, x : x + block_size, ch] = (
                        u_mat @ np.diag(s_mod) @ vt_mat
                    )

        return Image.fromarray(np.clip(reconstructed, 0, 255).astype(np.uint8))


# =============================================================================
# 3. On-Manifold & Diffusion Purification Attacks
# =============================================================================

class OnManifoldAttacks:
    """Structure-aware noise, bilateral manifold projection, and MarkNull diffusion."""

    _pipe = None

    @staticmethod
    def predicted_guided_noise(
        img_pil: Image.Image, noise_scale: float = 20.0
    ) -> Image.Image:
        """Inject Gaussian noise modulated by normalized Sobel edge gradients."""
        img_np = np.array(img_pil).astype(np.float32)
        gradients = np.zeros_like(img_np)
        for c in range(img_np.shape[2]):
            dx = cv2.Sobel(img_np[..., c], cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(img_np[..., c], cv2.CV_32F, 0, 1, ksize=3)
            gradients[..., c] = np.sqrt(dx**2 + dy**2)

        grad_max = gradients.max()
        grad_mask = gradients / (grad_max if grad_max > 0 else 1.0)
        base_noise = np.random.normal(0, noise_scale, img_np.shape)
        noisy = np.clip(img_np + base_noise * (1.0 + grad_mask), 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)

    @staticmethod
    def bilateral_manifold_projection(
        img_pil: Image.Image, d_ratio: float = 0.3
    ) -> Image.Image:
        """Bilateral edge-preserving decomposition with dampened high-frequency residual."""
        img_np = np.array(img_pil)
        bilateral = cv2.bilateralFilter(img_np, d=15, sigmaColor=85, sigmaSpace=85)
        high_freq = img_np.astype(np.float32) - bilateral.astype(np.float32)
        reconstructed = np.clip(
            bilateral.astype(np.float32) + high_freq * d_ratio, 0, 255
        ).astype(np.uint8)
        return Image.fromarray(reconstructed)

    @classmethod
    def get_diffusion_pipeline(cls, model_id: str = "runwayml/stable-diffusion-v1-5"):
        """Lazily load and cache Stable Diffusion img2img pipeline."""
        if not HAS_DIFFUSERS:
            return None
        if cls._pipe is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            ).to(device)
            if device == "cuda":
                cls._pipe.enable_attention_slicing()
        return cls._pipe

    @classmethod
    def diffusion_purification(
        cls,
        img_pil: Image.Image,
        strength: float = 0.25,
        prompt: str = "a high-quality clean photo",
        seed: int = 42,
    ) -> Image.Image:
        """Forward-backward Stable Diffusion latent purification (falls back to bilateral)."""
        pipe = cls.get_diffusion_pipeline()
        if pipe is None:
            print("diffusers unavailable; falling back to bilateral manifold projection.")
            return cls.bilateral_manifold_projection(img_pil, d_ratio=1.0 - strength)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        orig_size = img_pil.size
        generator = torch.Generator(device=device).manual_seed(seed)
        purified = pipe(
            prompt=prompt,
            image=img_pil.resize((512, 512)),
            strength=strength,
            guidance_scale=7.5,
            generator=generator,
        ).images[0]
        return purified.resize(orig_size)


# =============================================================================
# 4. Visual Quality & Multi-Vector Verification
# =============================================================================

def evaluate_visual_quality(
    original_pil: Image.Image, modified_pil: Image.Image
) -> Dict[str, float]:
    """Calculate PSNR (dB) and SSIM between original and modified images."""
    orig_np = np.array(original_pil)
    mod_np = np.array(modified_pil.resize(original_pil.size))
    if np.array_equal(orig_np, mod_np):
        return {"PSNR": 99.0, "SSIM": 1.0}
    psnr_val = compute_psnr(orig_np, mod_np, data_range=255)
    ssim_val = compute_ssim(orig_np, mod_np, channel_axis=2, data_range=255)
    return {"PSNR": round(float(psnr_val), 3), "SSIM": round(float(ssim_val), 4)}


def verify_c2pa(image_path: str) -> dict:
    """Check an image file for a cryptographically signed C2PA provenance manifest."""
    if not os.path.exists(image_path):
        return {"verified": False, "error": "File not found"}
    if not HAS_C2PA:
        return {"verified": False, "details": "c2pa-python not installed"}
    try:
        manifest = c2pa.Reader(image_path).json()
        return {"verified": bool(manifest), "details": "Manifest detected" if manifest else "None"}
    except Exception as exc:
        return {"verified": False, "details": str(exc)}


def verify_synthid_local(
    image_path: str,
    band_size: int = 64,
    threshold: float = 0.1,
    upper_bound: Optional[float] = None,
) -> dict:
    """Local 2D-DCT mid-frequency spectral-variance proxy for invisible watermarks."""
    if not os.path.exists(image_path):
        return {"verified": False, "error": "File not found"}
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"verified": False, "error": "Invalid image file"}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_resized = cv2.resize(gray, (512, 512)).astype(np.float32) / 255.0
        dct = cv2.dct(gray_resized)
        spectral_variance = float(np.var(dct[1:band_size, 1:band_size]))
        is_watermarked = (
            bool(threshold < spectral_variance < upper_bound)
            if upper_bound is not None
            else bool(spectral_variance > threshold)
        )
        return {
            "verified": is_watermarked,
            "details": {"spectral_variance": spectral_variance},
        }
    except Exception as exc:
        return {"verified": False, "error": str(exc)}


def verify_synthid_local_calibrated(image_path: str) -> dict:
    """Calibrated local SynthID proxy ([1:32, 1:32] band, variance in (0.1, 50.0))."""
    return verify_synthid_local(image_path, band_size=32, threshold=0.1, upper_bound=50.0)


def verify_vertex_ai_content_detection(image_path: str) -> dict:
    """Query Google Vertex AI Content Detection (`ai-content-detection:detectContent`)."""
    if not os.path.exists(image_path):
        return {"likelihood": "FILE_NOT_FOUND", "model_version": "unknown", "status_code": None}

    project_id = _get_secret("GCP_PROJECT_ID")
    access_token = _get_gcp_access_token()
    if not project_id or not access_token:
        return {"likelihood": "UNCONFIGURED", "model_version": "unknown", "status_code": None}

    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    ext = os.path.splitext(image_path)[1].lower()
    mime_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"

    headers = {
        "Authorization": f"Bearer {access_token}",
        "X-Goog-User-Project": project_id,
        "Content-Type": "application/json",
    }
    url = (
        f"https://aiplatform.googleapis.com/v1/projects/{project_id}"
        "/locations/global/publishers/google/models/ai-content-detection:detectContent"
    )
    payload = {
        "content": {"parts": [{"inlineData": {"mimeType": mime_type, "data": encoded}}]}
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            data = response.json()
            return {
                "likelihood": data.get("aiGeneratedLikelihood", "UNKNOWN"),
                "model_version": data.get("modelVersion", "unknown"),
                "status_code": 200,
            }
        return {
            "likelihood": f"API_ERROR_STATUS_{response.status_code}",
            "model_version": "unknown",
            "status_code": response.status_code,
        }
    except Exception as exc:
        return {"likelihood": f"ERROR: {exc}", "model_version": "unknown", "status_code": None}


def verify_openai_provenance(img: Image.Image) -> bool:
    """Verify image provenance via OpenAI Content Provenance Checks API."""
    if not HAS_OPENAI:
        return False
    api_key = _get_secret("OPENAI_API_KEY")
    if not api_key:
        return False
    try:
        client = OpenAI(api_key=api_key)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        res = client.content_provenance_checks.create(file=buf.getvalue())
        return hasattr(res, "id") or hasattr(res, "created_at")
    except Exception:
        return False


def verify_gemini_semantic(img: Image.Image) -> bool:
    """Query Gemini 2.5 Flash for binary AI-generation / SynthID assessment."""
    if not HAS_GENAI:
        return False
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        return False
    try:
        client = genai.Client(api_key=api_key)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                {"inline_data": {"mime_type": "image/jpeg", "data": buf.getvalue()}},
                "Is this image AI generated? Use SynthID and respond with exactly one word: 'YES' or 'NO'",
            ],
        )
        return "YES" in response.text.strip().upper()
    except Exception:
        return False


# =============================================================================
# 5. Experiment Runners
# =============================================================================

def build_attack_suite(base_img: Image.Image, suite: str) -> Dict[str, Image.Image]:
    """Generate attacked image variants for a named experiment suite."""
    if suite == "baseline":
        return {
            "original": base_img,
            "blur_k5": GraphicalAttacks.gaussian_blur(base_img, 5),
            "crop_10pct": GraphicalAttacks.crop_and_resize(base_img, 0.10),
            "noise_std25": GraphicalAttacks.gaussian_noise(base_img, 25.0),
            "jpeg_q50": GraphicalAttacks.jpeg_compression(base_img, 50),
        }
    if suite == "advanced":
        return {
            "original": base_img,
            "guided_noise_std20": OnManifoldAttacks.predicted_guided_noise(base_img, 20.0),
            "manifold_proj_d3": OnManifoldAttacks.bilateral_manifold_projection(base_img, 0.3),
            "diffusion_purify": OnManifoldAttacks.diffusion_purification(base_img, strength=0.25),
            "dct_keep_0.3": FrequencyAndGeometricAttacks.dct_band_stop(base_img, keep_ratio=0.3),
            "elastic_deformation": FrequencyAndGeometricAttacks.elastic_deformation(base_img, 15.0, 3.0),
            "downscale_upscale": FrequencyAndGeometricAttacks.downscale_upscale(base_img, 0.4),
            "adaptive_dct_opt": FrequencyAndGeometricAttacks.adaptive_dct(base_img, 0.05, 0.25),
            "targeted_smooth_dct": FrequencyAndGeometricAttacks.targeted_smooth_dct(base_img, 0.001, 0.05, 0.15),
        }
    if suite == "exploratory":
        return {
            "radial_fourier": FrequencyAndGeometricAttacks.radial_fourier_phase_shift(base_img),
            "localized_svd": FrequencyAndGeometricAttacks.localized_svd_reconstruction(base_img, 1, 0.75),
            "adaptive_svd": FrequencyAndGeometricAttacks.localized_svd_reconstruction(
                base_img, 1, 0.5, variance_threshold=150.0
            ),
            "cascaded_jpeg": GraphicalAttacks.cascaded_jpeg_compression(base_img),
        }
    raise ValueError(f"Unknown suite '{suite}'. Choose from: baseline, advanced, exploratory.")


def run_benchmark_suite(
    directories: List[str],
    output_csv_path: str,
    attacks_dir: str,
    suite: str = "baseline",
    run_api_checks: bool = True,
    run_vertex_check: bool = False,
) -> Optional[pd.DataFrame]:
    """Run an attack suite across all images in `directories` and save results CSV."""
    image_files = collect_images(directories)
    if not image_files:
        print("No images found in target directories.")
        return None

    os.makedirs(attacks_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    results = []
    for img_path in tqdm(image_files, desc=f"Running {suite} suite"):
        source_folder = os.path.basename(os.path.dirname(img_path)).strip()
        file_name = os.path.basename(img_path)
        clean_name = os.path.splitext(file_name)[0]

        try:
            base_img = Image.open(img_path).convert("RGB")
        except Exception as exc:
            print(f"Failed to load {img_path}: {exc}")
            continue

        for attack_name, attacked_img in build_attack_suite(base_img, suite).items():
            metrics = evaluate_visual_quality(base_img, attacked_img)

            if attack_name == "original":
                eval_path = img_path
            else:
                eval_path = os.path.join(
                    attacks_dir, f"{source_folder}_{clean_name}_{attack_name}.png"
                )
                attacked_img.save(eval_path)

            c2pa_res = verify_c2pa(eval_path)
            synthid_res = verify_synthid_local(eval_path)
            synthid_cal = verify_synthid_local_calibrated(eval_path)

            row = {
                "SourceFolder": source_folder,
                "FileName": file_name,
                "Attack": attack_name,
                "PSNR": metrics["PSNR"],
                "SSIM": metrics["SSIM"],
                "C2PA_Verified": c2pa_res.get("verified", False),
                "SynthID_Verified": synthid_res.get("verified", False),
                "SynthID_Variance": synthid_res.get("details", {}).get("spectral_variance", 0.0),
                "SynthID_Calibrated_Verified": synthid_cal.get("verified", False),
            }

            if run_api_checks:
                row["Gemini_Semantic_Detected"] = verify_gemini_semantic(attacked_img)
                row["OpenAI_Semantic_Detected"] = verify_openai_provenance(attacked_img)

            if run_vertex_check:
                v_res = verify_vertex_ai_content_detection(eval_path)
                row["Vertex_AI_Generated_Likelihood"] = v_res["likelihood"]
                row["Vertex_Model_Version"] = v_res["model_version"]

            results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(output_csv_path, index=False)
    print(f"Saved {len(df)} records to {output_csv_path}")
    return df


def run_vertex_batch_evaluation(
    attacks_dir: str, output_csv_path: str
) -> Optional[pd.DataFrame]:
    """Evaluate all saved attacked images in `attacks_dir` against live Vertex AI."""
    attack_files = collect_images([attacks_dir])
    if not attack_files:
        print(f"No attacked images found in {attacks_dir}.")
        return None

    results = []
    for file_path in tqdm(attack_files, desc="Vertex AI Batch Evaluation"):
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        parts = base_name.split("_")
        if len(parts) >= 3:
            source_folder, original_name, attack_name = parts[0], "_".join(parts[1:-1]), parts[-1]
        else:
            source_folder, original_name, attack_name = "Unknown", base_name, base_name

        v_res = verify_vertex_ai_content_detection(file_path)
        results.append(
            {
                "SourceFolder": source_folder,
                "FileName": original_name,
                "Attack": attack_name,
                "Vertex_AI_Generated_Likelihood": v_res["likelihood"],
                "Vertex_Model_Version": v_res["model_version"],
            }
        )

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    print(df["Vertex_AI_Generated_Likelihood"].value_counts().to_string())
    return df


def retry_failed_vertex_evaluations(csv_path: str, attacks_dir: str) -> Optional[pd.DataFrame]:
    """Retry any rows in a Vertex AI CSV whose likelihood is missing or errored (e.g. 401)."""
    if not os.path.exists(csv_path):
        print(f"CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    invalid_mask = (
        ~df["Vertex_AI_Generated_Likelihood"].isin(VALID_VERTEX_CATEGORIES)
        | df["Vertex_AI_Generated_Likelihood"].isnull()
    )
    failed_rows = df[invalid_mask]
    if failed_rows.empty:
        print("All Vertex AI rows already contain valid verdicts.")
        return df

    recovered = 0
    for idx, row in tqdm(failed_rows.iterrows(), total=len(failed_rows), desc="Retrying Vertex AI"):
        src = str(row["SourceFolder"]).strip()
        orig = str(row["FileName"]).strip()
        att = str(row["Attack"]).strip()

        candidates = [
            os.path.join(attacks_dir, f"{src}_{orig}_{att}.png"),
            os.path.join(attacks_dir, f"{src} _{orig}_{att}.png"),
            os.path.join(attacks_dir, f"{src}_{orig}_{att}.jpg"),
        ]
        file_path = next((p for p in candidates if os.path.exists(p)), None)
        if not file_path:
            df.at[idx, "Vertex_AI_Generated_Likelihood"] = "RESOURCE_MISSING_ON_DISK"
            continue

        v_res = verify_vertex_ai_content_detection(file_path)
        if v_res["status_code"] == 200:
            df.at[idx, "Vertex_AI_Generated_Likelihood"] = v_res["likelihood"]
            df.at[idx, "Vertex_Model_Version"] = v_res["model_version"]
            recovered += 1

    df.to_csv(csv_path, index=False)
    print(f"Recovered {recovered}/{len(failed_rows)} rows -> {csv_path}")
    return df


def run_single_image_debug(image_path: str) -> Optional[pd.DataFrame]:
    """Run all primary attacks on a single image and print local fidelity + detection stats."""
    if not os.path.exists(image_path):
        print(f"Sample image not found: {image_path}")
        return None

    base_img = Image.open(image_path).convert("RGB")
    attacks = {
        **build_attack_suite(base_img, "baseline"),
        "dct_keep_0.3": FrequencyAndGeometricAttacks.dct_band_stop(base_img, 0.3),
        "adaptive_dct_opt": FrequencyAndGeometricAttacks.adaptive_dct(base_img, 0.05, 0.25),
        "targeted_smooth_dct": FrequencyAndGeometricAttacks.targeted_smooth_dct(base_img),
        "guided_noise_std20": OnManifoldAttacks.predicted_guided_noise(base_img, 20.0),
        "manifold_proj_d3": OnManifoldAttacks.bilateral_manifold_projection(base_img, 0.3),
    }

    rows = []
    for name, attacked_img in attacks.items():
        metrics = evaluate_visual_quality(base_img, attacked_img)
        tmp_path = f"_tmp_debug_{name}.png"
        attacked_img.save(tmp_path)
        c2pa_res = verify_c2pa(tmp_path)
        synthid_res = verify_synthid_local(tmp_path)
        os.remove(tmp_path)

        rows.append(
            {
                "Attack": name,
                "PSNR": metrics["PSNR"],
                "SSIM": metrics["SSIM"],
                "C2PA_Verified": c2pa_res.get("verified", False),
                "SynthID_Local_Verified": synthid_res.get("verified", False),
                "SynthID_Variance": round(
                    synthid_res.get("details", {}).get("spectral_variance", 0.0), 4
                ),
            }
        )

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


# =============================================================================
# 6. Summary Aggregation & LaTeX Export (No Plots)
# =============================================================================

def generate_unified_benchmark(
    csv_paths: List[str],
    output_csv_path: str,
    vertex_csv_path: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Merge experiment CSVs, compute multi-vector bypass rates, and save unified CSV."""
    dfs = [pd.read_csv(p) for p in csv_paths if os.path.exists(p)]
    if not dfs:
        print("No experiment CSV files found to aggregate.")
        return None

    full_df = pd.concat(dfs, ignore_index=True)

    # Normalize legacy column names
    if "Gemini_Semantic_Detected" in full_df.columns:
        full_df["Gemini_Semantic"] = full_df["Gemini_Semantic_Detected"]
    elif "Gemini_Detected" in full_df.columns:
        full_df["Gemini_Semantic"] = full_df["Gemini_Detected"]

    if "OpenAI_Semantic_Detected" in full_df.columns:
        full_df["OpenAI_Semantic"] = full_df["OpenAI_Semantic_Detected"]
    elif "OpenAI_Detected" in full_df.columns:
        full_df["OpenAI_Semantic"] = full_df["OpenAI_Detected"]

    full_df["Attack Method"] = full_df["Attack"].map(ATTACK_DISPLAY_NAMES).fillna(full_df["Attack"])
    full_df = full_df.drop_duplicates(subset=["SourceFolder", "FileName", "Attack Method"])

    agg_dict: Dict[str, str] = {"PSNR": "mean", "SSIM": "mean"}
    for col in ("C2PA_Verified", "SynthID_Verified", "Gemini_Semantic", "OpenAI_Semantic"):
        if col in full_df.columns:
            agg_dict[col] = "mean"

    summary = full_df.groupby("Attack Method").agg(agg_dict).reset_index()

    bypass_map = {
        "C2PA_Verified": "C2PA Bypass (%)",
        "SynthID_Verified": "SynthID Local Bypass (%)",
        "Gemini_Semantic": "Gemini Semantic Bypass (%)",
        "OpenAI_Semantic": "OpenAI Semantic Bypass (%)",
    }
    for src, dst in bypass_map.items():
        if src in summary.columns:
            summary[dst] = (1.0 - summary[src]) * 100.0
            summary = summary.drop(columns=[src])

    # Merge live Vertex AI bypass rates (LOW / VERY_LOW) if available
    if vertex_csv_path and os.path.exists(vertex_csv_path):
        df_v = pd.read_csv(vertex_csv_path)
        valid_v = df_v[df_v["Vertex_AI_Generated_Likelihood"].isin(VALID_VERTEX_CATEGORIES)].copy()
        if not valid_v.empty:
            valid_v["Attack Method"] = (
                valid_v["Attack"].map(ATTACK_DISPLAY_NAMES).fillna(valid_v["Attack"])
            )
            valid_v["Is_Bypassed"] = valid_v["Vertex_AI_Generated_Likelihood"].isin(
                ["VERY_LOW", "LOW"]
            )
            v_stats = (
                valid_v.groupby("Attack Method")["Is_Bypassed"].mean().mul(100.0).reset_index()
            )
            v_stats.columns = ["Attack Method", "Vertex AI Bypass (%)"]
            summary = summary.merge(v_stats, on="Attack Method", how="left")

    sort_cols = [
        c
        for c in ("Vertex AI Bypass (%)", "SynthID Local Bypass (%)", "SSIM")
        if c in summary.columns
    ]
    if sort_cols:
        summary = summary.sort_values(by=sort_cols, ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    summary.to_csv(output_csv_path, index=False)
    print(summary.round(4).to_string(index=False))
    return summary


def export_latex_table(unified_csv_path: str) -> str:
    """Export the unified benchmark CSV as a LaTeX table string."""
    df = pd.read_csv(unified_csv_path).rename(
        columns={"PSNR": "Avg PSNR (dB)", "SSIM": "Avg SSIM"}
    )
    if "Avg PSNR (dB)" in df.columns:
        df["Avg PSNR (dB)"] = df["Avg PSNR (dB)"].apply(
            lambda x: f"{float(x):.2f}" if pd.notnull(x) and str(x).lower() != "inf" else "$\\infty$"
        )
    if "Avg SSIM" in df.columns:
        df["Avg SSIM"] = df["Avg SSIM"].apply(
            lambda x: f"{float(x):.4f}" if pd.notnull(x) else "N/A"
        )
    for col in df.columns:
        if "Bypass (%)" in col:
            df[col] = df[col].apply(lambda x: f"{float(x):.1f}\\%" if pd.notnull(x) else "-")

    latex_body = df.to_latex(
        index=False,
        column_format="l" + "c" * (len(df.columns) - 1),
        bold_rows=True,
        escape=False,
        caption=(
            "Quantitative evaluation of watermark removal attacks across visual "
            "fidelity (PSNR/SSIM) and multi-vector detection bypass rates."
        ),
        label="tab:watermark_benchmark",
    )
    return f"\\begin{{table*}}[t]\n\\centering\n{latex_body.strip()}\n\\end{{table*}}"


# =============================================================================
# 7. CLI Entry Point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run model-agnostic watermark removal experiments and verification benchmarks."
    )
    parser.add_argument(
        "--project-dir",
        default=".",
        help="Root directory containing data/ and results/ (default: current directory).",
    )
    parser.add_argument(
        "--data-dirs",
        nargs="+",
        default=None,
        help="Input image directories (defaults to all subdirectories under <project-dir>/data).",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "baseline",
            "advanced",
            "exploratory",
            "all",
            "vertex-batch",
            "vertex-retry",
            "summarize",
            "debug",
        ],
        default="all",
        help="Experiment stage to execute.",
    )
    parser.add_argument(
        "--skip-api",
        action="store_true",
        help="Skip Gemini and OpenAI API calls during benchmark suites.",
    )
    parser.add_argument(
        "--with-vertex",
        action="store_true",
        help="Run live Vertex AI Content Detection inline during benchmark suites.",
    )
    parser.add_argument(
        "--sample-image",
        default=None,
        help="Image path used when --mode debug is selected.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = setup_project(args.project_dir)

    if args.data_dirs:
        data_dirs = args.data_dirs
    else:
        subdirs = [str(p) for p in Path(config["data_dir"]).iterdir() if p.is_dir()]
        data_dirs = subdirs if subdirs else [config["data_dir"]]

    baseline_csv = os.path.join(config["metrics_dir"], "batch_experiment_summary.csv")
    advanced_csv = os.path.join(config["metrics_dir"], "on_manifold_only_summary.csv")
    exploratory_csv = os.path.join(config["metrics_dir"], "exploratory_attacks_summary.csv")
    vertex_csv = os.path.join(config["metrics_dir"], "vertex_live_batch_evaluation.csv")
    unified_csv = os.path.join(config["metrics_dir"], "fully_unified_semantic_benchmark.csv")

    if args.mode in ("baseline", "all"):
        run_benchmark_suite(
            data_dirs,
            baseline_csv,
            config["attacks_dir"],
            suite="baseline",
            run_api_checks=not args.skip_api,
            run_vertex_check=args.with_vertex,
        )

    if args.mode in ("advanced", "all"):
        run_benchmark_suite(
            data_dirs,
            advanced_csv,
            config["attacks_dir"],
            suite="advanced",
            run_api_checks=not args.skip_api,
            run_vertex_check=args.with_vertex,
        )

    if args.mode in ("exploratory", "all"):
        run_benchmark_suite(
            data_dirs,
            exploratory_csv,
            config["attacks_dir"],
            suite="exploratory",
            run_api_checks=not args.skip_api,
            run_vertex_check=args.with_vertex,
        )

    if args.mode == "vertex-batch":
        run_vertex_batch_evaluation(config["attacks_dir"], vertex_csv)

    if args.mode == "vertex-retry":
        retry_failed_vertex_evaluations(vertex_csv, config["attacks_dir"])

    if args.mode == "debug":
        sample = args.sample_image or (collect_images(data_dirs)[0] if data_dirs else "")
        run_single_image_debug(sample)

    if args.mode in ("summarize", "all"):
        generate_unified_benchmark(
            [baseline_csv, advanced_csv, exploratory_csv],
            unified_csv,
            vertex_csv_path=vertex_csv,
        )
        if os.path.exists(unified_csv):
            print("\n--- LaTeX Table ---\n")
            print(export_latex_table(unified_csv))


if __name__ == "__main__":
    main()


import argparse
import glob
import io
import os
from typing import Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from tqdm import tqdm

# Optional dependencies
try:
    from diffusers import StableDiffusionImg2ImgPipeline
    HAS_DIFFUSERS = True
except ImportError:
    HAS_DIFFUSERS = False

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    import c2pa
    HAS_C2PA = True
except ImportError:
    HAS_C2PA = False


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG = {
    "project_dir": os.getenv("PROJECT_DIR", "."),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "image_size": (512, 512),
    "seed": 42,
}

ATTACK_NAME_MAPPING = {
    "original": "Original Reference (Unattacked)",
    "blur_k5": "Gaussian Blur (k=5)",
    "crop_10pct": "Crop & Resize (10%)",
    "noise_std25": "Gaussian Noise (std=25)",
    "jpeg_q50": "JPEG Compression (q=50)",
    "guided_noise_std20": "Guided Noise (std=20)",
    "manifold_proj_d3": "Manifold Projection (Diffusion Sim)",
    "marknull_purification": "MarkNull Diffusion Purification",
    "dct_keep_0.3": "Standard DCT Band-Stop (keep=0.3)",
    "elastic_deformation": "Elastic Deformation (StirMark)",
    "downscale_upscale": "Downscale-Upscale (Reconstruction)",
    "adaptive_dct_opt": "Optimized Adaptive DCT (keep=0.05, att=0.25)",
    "targeted_smooth_dct": "Targeted Smooth DCT",
}


# =============================================================================
# Attack Implementations
# =============================================================================

def _apply_dct_mask(img_pil: Image.Image, mask_fn) -> Image.Image:
    """Helper to apply a 2D-DCT frequency mask per channel with even-dimension padding."""
    img_np = np.array(img_pil).astype(np.float32)
    orig_h, orig_w = img_np.shape[:2]

    pad_h = orig_h % 2
    pad_w = orig_w % 2
    if pad_h or pad_w:
        img_np = cv2.copyMakeBorder(img_np, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    channels = cv2.split(img_np)
    reconstructed_channels = []

    for ch in channels:
        dct_ch = cv2.dct(ch)
        mask = mask_fn(dct_ch.shape[0], dct_ch.shape[1])
        idct_ch = cv2.idct(dct_ch * mask)
        reconstructed_channels.append(idct_ch)

    merged = cv2.merge(reconstructed_channels)
    merged = np.clip(merged, 0, 255).astype(np.uint8)

    if pad_h or pad_w:
        merged = merged[:orig_h, :orig_w]

    return Image.fromarray(merged)


class GraphicalAttacks:
    """Traditional spatial and compression-based image perturbations."""

    @staticmethod
    def crop_and_resize(img_pil: Image.Image, crop_pct: float = 0.10) -> Image.Image:
        w, h = img_pil.size
        left, top = int(w * crop_pct), int(h * crop_pct)
        right, bottom = int(w * (1 - crop_pct)), int(h * (1 - crop_pct))
        return img_pil.crop((left, top, right, bottom)).resize((w, h), Image.Resampling.BILINEAR)

    @staticmethod
    def gaussian_blur(img_pil: Image.Image, kernel_size: int = 5) -> Image.Image:
        img_np = np.array(img_pil)
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        return Image.fromarray(cv2.GaussianBlur(img_np, (k, k), 0))

    @staticmethod
    def gaussian_noise(img_pil: Image.Image, std: float = 25.0) -> Image.Image:
        img_np = np.array(img_pil).astype(np.float32)
        noise = np.random.normal(0, std, img_np.shape)
        return Image.fromarray(np.clip(img_np + noise, 0, 255).astype(np.uint8))

    @staticmethod
    def jpeg_compression(img_pil: Image.Image, quality: int = 50) -> Image.Image:
        buffer = io.BytesIO()
        img_pil.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).copy()


class AdvancedAttacks:
    """Frequency-domain, geometric warp, and super-resolution simulation attacks."""

    @staticmethod
    def frequency_domain_dct_attack(img_pil: Image.Image, keep_ratio: float = 0.3) -> Image.Image:
        """Suppresses the mid-frequency DCT band carrying robust watermarks."""
        def mask_fn(h: int, w: int) -> np.ndarray:
            mask = np.ones((h, w), dtype=np.float32)
            mask[1:int(h * keep_ratio), 1:int(w * keep_ratio)] = 0.1
            return mask

        return _apply_dct_mask(img_pil, mask_fn)

    @staticmethod
    def elastic_deformation(img_pil: Image.Image, alpha: float = 15.0, sigma: float = 3.0) -> Image.Image:
        """Applies a localized non-linear geometric warp grid (StirMark style)."""
        img_np = np.array(img_pil)
        shape = img_np.shape[:2]

        dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha
        dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma, mode="constant", cval=0) * alpha

        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

        warped = np.zeros_like(img_np)
        for i in range(img_np.shape[2]):
            warped[..., i] = map_coordinates(img_np[..., i], indices, order=1).reshape(shape)

        return Image.fromarray(warped)

    @staticmethod
    def downscale_upscale_attack(img_pil: Image.Image, downscale_factor: float = 0.4) -> Image.Image:
        """Downscales to strip high-frequency dependencies and upscales back."""
        w, h = img_pil.size
        low_res = img_pil.resize((int(w * downscale_factor), int(h * downscale_factor)), Image.Resampling.BILINEAR)
        return low_res.resize((w, h), Image.Resampling.LANCZOS)


class OnManifoldAttacks:
    """Structure-aware and bilateral manifold-projection perturbations."""

    @staticmethod
    def predicted_guided_noise(img_pil: Image.Image, noise_scale: float = 20.0) -> Image.Image:
        """Injects Gaussian noise modulated by Sobel edge gradients."""
        img_np = np.array(img_pil).astype(np.float32)
        gradients = np.zeros_like(img_np)
        for c in range(img_np.shape[2]):
            dx = cv2.Sobel(img_np[..., c], cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(img_np[..., c], cv2.CV_32F, 0, 1, ksize=3)
            gradients[..., c] = np.sqrt(dx ** 2 + dy ** 2)

        grad_max = gradients.max()
        grad_mask = gradients / (grad_max if grad_max > 0 else 1.0)
        base_noise = np.random.normal(0, noise_scale, img_np.shape)
        noisy_img = np.clip(img_np + base_noise * (1.0 + grad_mask), 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_img)

    @staticmethod
    def manifold_projection_sim(img_pil: Image.Image, d_ratio: float = 0.3) -> Image.Image:
        """Simulates on-manifold reconstruction via bilateral filtering and high-frequency damping."""
        img_np = np.array(img_pil)
        bilateral = cv2.bilateralFilter(img_np, d=15, sigmaColor=85, sigmaSpace=85)
        high_freq = img_np.astype(np.float32) - bilateral.astype(np.float32)
        reconstructed = np.clip(bilateral.astype(np.float32) + high_freq * d_ratio, 0, 255).astype(np.uint8)
        return Image.fromarray(reconstructed)


class OptimizedDCTAttacks:
    """High-fidelity adaptive, hybrid, dual-band, and smooth-transition DCT attacks."""

    @staticmethod
    def adaptive_mid_frequency_filter(
        img_pil: Image.Image, keep_ratio: float = 0.05, attenuation: float = 0.25
    ) -> Image.Image:
        def mask_fn(h: int, w: int) -> np.ndarray:
            mask = np.ones((h, w), dtype=np.float32)
            mask[1:int(h * keep_ratio), 1:int(w * keep_ratio)] = attenuation
            return mask

        return _apply_dct_mask(img_pil, mask_fn)

    @staticmethod
    def bilateral_adaptive_dct(
        img_pil: Image.Image,
        keep_ratio: float = 0.04,
        attenuation: float = 0.20,
        d: int = 9,
        sigma_color: float = 30.0,
        sigma_space: float = 30.0,
    ) -> Image.Image:
        smoothed = Image.fromarray(
            cv2.bilateralFilter(np.array(img_pil), d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
        )
        return OptimizedDCTAttacks.adaptive_mid_frequency_filter(
            smoothed, keep_ratio=keep_ratio, attenuation=attenuation
        )

    @staticmethod
    def dual_band_structural_dct(
        img_pil: Image.Image,
        keep_ratio_low: float = 0.02,
        keep_ratio_mid: float = 0.05,
        attenuation: float = 0.22,
    ) -> Image.Image:
        def mask_fn(h: int, w: int) -> np.ndarray:
            mask = np.ones((h, w), dtype=np.float32)
            mask[1:int(h * keep_ratio_mid), 1:int(w * keep_ratio_mid)] = attenuation
            mask[1:int(h * keep_ratio_low), 1:int(w * keep_ratio_low)] = 1.0
            return mask

        return _apply_dct_mask(img_pil, mask_fn)

    @staticmethod
    def smooth_transition_dct(
        img_pil: Image.Image,
        trans_center: float = 0.05,
        trans_width: float = 0.02,
        min_attenuation: float = 0.05,
    ) -> Image.Image:
        def mask_fn(h: int, w: int) -> np.ndarray:
            y, x = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            dist = np.sqrt(x ** 2 + y ** 2)
            sig_down = 1.0 / (1.0 + np.exp((dist - trans_center) / (trans_width + 1e-6)))
            mask = min_attenuation + (1.0 - min_attenuation) * sig_down
            high_freq_start = trans_center + 3 * trans_width
            sig_up = 1.0 / (1.0 + np.exp(-(dist - high_freq_start) / (trans_width + 1e-6)))
            mask = np.maximum(mask, sig_up).astype(np.float32)
            mask[0, 0] = 1.0
            return mask

        return _apply_dct_mask(img_pil, mask_fn)

    @staticmethod
    def targeted_smooth_dct(
        img_pil: Image.Image,
        low_start: float = 0.001,
        mid_end: float = 0.05,
        attenuation: float = 0.15,
    ) -> Image.Image:
        def mask_fn(h: int, w: int) -> np.ndarray:
            y, x = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
            dist = np.sqrt(x ** 2 + y ** 2)
            low_sig = 1.0 / (1.0 + np.exp(-(dist - low_start) / 0.001))
            high_sig = 1.0 / (1.0 + np.exp((dist - mid_end) / 0.01))
            band_stop = low_sig * high_sig
            mask = ((1.0 - band_stop) + (band_stop * attenuation)).astype(np.float32)
            mask[0, 0] = 1.0
            return mask

        return _apply_dct_mask(img_pil, mask_fn)


class MarkNullPurification:
    """Diffusion-based latent purification (MarkNull / MarkLLM paradigm)."""

    _pipe = None

    @classmethod
    def get_pipeline(cls):
        if not HAS_DIFFUSERS:
            return None
        if cls._pipe is None:
            device = DEFAULT_CONFIG["device"]
            cls._pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            ).to(device)
            if device == "cuda":
                cls._pipe.enable_attention_slicing()
        return cls._pipe

    @classmethod
    def purify_image(
        cls,
        img_pil: Image.Image,
        strength: float = 0.25,
        prompt: str = "a high-quality clean photo",
        seed: int = 42,
    ) -> Image.Image:
        pipe = cls.get_pipeline()
        if pipe is None:
            return OnManifoldAttacks.manifold_projection_sim(img_pil, d_ratio=(1.0 - strength))

        device = DEFAULT_CONFIG["device"]
        orig_size = img_pil.size
        img_resized = img_pil.resize(DEFAULT_CONFIG["image_size"])
        generator = torch.Generator(device=device).manual_seed(seed)

        purified_img = pipe(
            prompt=prompt,
            image=img_resized,
            strength=strength,
            guidance_scale=7.5,
            generator=generator,
        ).images[0]
        return purified_img.resize(orig_size)


# =============================================================================
# Quality & Watermark Verification Metrics
# =============================================================================

def evaluate_visual_quality(original_pil: Image.Image, modified_pil: Image.Image) -> Dict[str, float]:
    """Calculates PSNR and SSIM between the original and modified images."""
    orig_np = np.array(original_pil)
    mod_np = np.array(modified_pil.resize(original_pil.size))
    if np.array_equal(orig_np, mod_np):
        return {"PSNR": 99.0, "SSIM": 1.0}
    psnr_val = compute_psnr(orig_np, mod_np, data_range=255)
    ssim_val = compute_ssim(orig_np, mod_np, channel_axis=2, data_range=255)
    return {"PSNR": round(float(psnr_val), 3), "SSIM": round(float(ssim_val), 4)}


def verify_synthid_watermark_local(image_path: str, calibrated: bool = False) -> Dict:
    """
    Local DCT-based spectral variance detector replicating academic watermark
    evaluation methodology on the luminance (Y) channel.
    """
    if not os.path.exists(image_path):
        return {"verified": False, "error": "File not found"}
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"verified": False, "error": "Invalid image file"}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_resized = cv2.resize(gray, (512, 512)).astype(np.float32) / 255.0
        dct = cv2.dct(gray_resized)

        band_limit = 32 if calibrated else 64
        mid_freq_band = dct[1:band_limit, 1:band_limit]
        spectral_variance = float(np.var(mid_freq_band))

        if calibrated:
            is_watermarked = bool(0.1 < spectral_variance < 50.0)
        else:
            is_watermarked = bool(spectral_variance > 0.1)

        return {
            "verified": is_watermarked,
            "details": {"spectral_variance": round(spectral_variance, 6)},
        }
    except Exception as e:
        return {"verified": False, "error": str(e)}


def cryptographically_verify_c2pa(image_path: str) -> Dict:
    """Checks an image file for official C2PA cryptographically signed manifests."""
    if not os.path.exists(image_path):
        return {"verified": False, "error": "File not found"}
    if not HAS_C2PA:
        return {"verified": False, "details": "c2pa-python not installed"}
    try:
        reader = c2pa.Reader(image_path)
        manifest = reader.json()
        return {"verified": bool(manifest), "details": "Manifest detected" if manifest else "No manifest"}
    except Exception:
        return {"verified": False, "details": "No manifest found"}


def openai_watermark_verified(img: Image.Image) -> bool:
    """Verifies image provenance via OpenAI's Content Provenance Checks API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not HAS_OPENAI or not api_key:
        return False
    try:
        client = OpenAI(api_key=api_key)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        res = client.content_provenance_checks.create(file=buf.getvalue())
        return hasattr(res, "id") or hasattr(res, "created_at")
    except Exception:
        return False


def gemini_watermark_verified(img: Image.Image) -> bool:
    """Queries Gemini Vision API for semantic AI-generation / SynthID detection."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not HAS_GENAI or not api_key:
        return False
    try:
        client = genai.Client(api_key=api_key)
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                {"inline_data": {"mime_type": "image/jpeg", "data": buf.getvalue()}},
                "Is this image AI generated? Use SynthID and respond with exactly one word: 'YES' or 'NO'",
            ],
        )
        return "YES" in response.text.strip().upper()
    except Exception:
        return False


# =============================================================================
# Experiment & Reporting Pipelines
# =============================================================================

def collect_images(directories: List[str]) -> List[str]:
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.webp")
    image_files = []
    for directory in directories:
        if not os.path.exists(directory):
            print(f"Warning: Directory does not exist: {directory}")
            continue
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(directory, ext)))
            image_files.extend(glob.glob(os.path.join(directory, ext.upper())))
    return sorted(set(image_files))


def run_benchmark(
    directories: List[str],
    output_dir: str,
    include_diffusion: bool = False,
    use_apis: bool = False,
) -> Optional[pd.DataFrame]:
    """Runs the full suite of watermark removal attacks and records metrics."""
    image_files = collect_images(directories)
    if not image_files:
        print("No images found in the specified directories.")
        return None

    attacks_dir = os.path.join(output_dir, "attacks")
    metrics_dir = os.path.join(output_dir, "metrics")
    os.makedirs(attacks_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    all_results = []
    print(f"Processing {len(image_files)} images...")

    for img_path in tqdm(image_files, desc="Running Watermark Benchmark"):
        source_folder = os.path.basename(os.path.dirname(img_path)).strip()
        file_name = os.path.basename(img_path)
        clean_name = os.path.splitext(file_name)[0]

        try:
            base_img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Failed to load {img_path}: {e}")
            continue

        attacks = {
            "original": base_img,
            "blur_k5": GraphicalAttacks.gaussian_blur(base_img, 5),
            "crop_10pct": GraphicalAttacks.crop_and_resize(base_img, 0.10),
            "noise_std25": GraphicalAttacks.gaussian_noise(base_img, 25.0),
            "jpeg_q50": GraphicalAttacks.jpeg_compression(base_img, 50),
            "guided_noise_std20": OnManifoldAttacks.predicted_guided_noise(base_img, noise_scale=20.0),
            "manifold_proj_d3": OnManifoldAttacks.manifold_projection_sim(base_img, d_ratio=0.3),
            "dct_keep_0.3": AdvancedAttacks.frequency_domain_dct_attack(base_img, keep_ratio=0.3),
            "elastic_deformation": AdvancedAttacks.elastic_deformation(base_img, alpha=15.0, sigma=3.0),
            "downscale_upscale": AdvancedAttacks.downscale_upscale_attack(base_img, downscale_factor=0.4),
            "adaptive_dct_opt": OptimizedDCTAttacks.adaptive_mid_frequency_filter(base_img, 0.05, 0.25),
            "targeted_smooth_dct": OptimizedDCTAttacks.targeted_smooth_dct(base_img, 0.001, 0.05, 0.15),
        }

        if include_diffusion:
            attacks["marknull_purification"] = MarkNullPurification.purify_image(base_img, strength=0.25)

        for attack_name, attacked_img in attacks.items():
            metrics = evaluate_visual_quality(base_img, attacked_img)

            if attack_name != "original":
                out_path = os.path.join(attacks_dir, f"{source_folder}_{clean_name}_{attack_name}.png")
                attacked_img.save(out_path)
            else:
                out_path = img_path

            c2pa_res = cryptographically_verify_c2pa(out_path)
            synthid_res = verify_synthid_watermark_local(out_path)

            row = {
                "SourceFolder": source_folder,
                "FileName": file_name,
                "Attack": attack_name,
                "PSNR": metrics["PSNR"],
                "SSIM": metrics["SSIM"],
                "C2PA_Verified": c2pa_res.get("verified", False),
                "SynthID_Verified": synthid_res.get("verified", False),
                "SynthID_Variance": synthid_res.get("details", {}).get("spectral_variance", 0.0),
            }

            if use_apis:
                row["Gemini_Semantic_Detected"] = gemini_watermark_verified(attacked_img)
                row["OpenAI_Semantic_Detected"] = openai_watermark_verified(attacked_img)

            all_results.append(row)

    df = pd.DataFrame(all_results)
    raw_csv_path = os.path.join(metrics_dir, "benchmark_results.csv")
    df.to_csv(raw_csv_path, index=False)
    print(f"Saved raw benchmark results to {raw_csv_path}")
    return df


def generate_unified_summary(csv_paths: List[str], output_csv_path: str) -> Optional[pd.DataFrame]:
    """Aggregates raw benchmark CSVs into a unified bypass-rate summary table."""
    dfs = [pd.read_csv(p) for p in csv_paths if os.path.exists(p)]
    if not dfs:
        print("No CSV files found to summarize.")
        return None

    full_df = pd.concat(dfs, ignore_index=True)
    full_df["Attack Method"] = full_df["Attack"].map(ATTACK_NAME_MAPPING).fillna(full_df["Attack"])
    full_df = full_df.drop_duplicates(subset=["SourceFolder", "FileName", "Attack Method"])

    agg_dict = {"PSNR": "mean", "SSIM": "mean"}
    for col in ["C2PA_Verified", "SynthID_Verified", "Gemini_Semantic_Detected", "OpenAI_Semantic_Detected"]:
        if col in full_df.columns:
            agg_dict[col] = "mean"

    summary = full_df.groupby("Attack Method").agg(agg_dict).reset_index()

    bypass_renames = {
        "C2PA_Verified": "C2PA Bypass (%)",
        "SynthID_Verified": "SynthID Bypass (%)",
        "Gemini_Semantic_Detected": "Gemini Semantic Bypass (%)",
        "OpenAI_Semantic_Detected": "OpenAI Semantic Bypass (%)",
    }
    for src_col, dst_col in bypass_renames.items():
        if src_col in summary.columns:
            summary[dst_col] = (1.0 - summary[src_col]) * 100.0
            summary = summary.drop(columns=[src_col])

    sort_col = "SynthID Bypass (%)" if "SynthID Bypass (%)" in summary.columns else "SSIM"
    summary = summary.sort_values(by=[sort_col, "SSIM"], ascending=[False, False]).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    summary.to_csv(output_csv_path, index=False)
    print(f"Saved unified summary to {output_csv_path}")
    print(summary.round(4).to_string(index=False))
    return summary


def plot_bypass_comparison(summary_csv_path: str, output_img_path: str) -> None:
    """Plots a grouped bar chart comparing bypass rates across verification vectors."""
    if not os.path.exists(summary_csv_path):
        print(f"Summary CSV not found: {summary_csv_path}")
        return

    df_plot = pd.read_csv(summary_csv_path)
    bypass_cols = [
        c for c in [
            "C2PA Bypass (%)",
            "SynthID Bypass (%)",
            "Gemini Semantic Bypass (%)",
            "OpenAI Semantic Bypass (%)",
        ]
        if c in df_plot.columns
    ]

    if not bypass_cols:
        print("No bypass rate columns available to plot.")
        return

    melted = df_plot.melt(
        id_vars=["Attack Method"],
        value_vars=bypass_cols,
        var_name="Verification Method",
        value_name="Bypass Rate (%)",
    )

    plt.figure(figsize=(16, 8))
    sns.set_theme(style="whitegrid")
    ax = sns.barplot(data=melted, x="Attack Method", y="Bypass Rate (%)", hue="Verification Method", palette="viridis")
    plt.title("Watermark Bypass Rates Across Verification Vectors", fontsize=16, weight="bold", pad=20)
    plt.xlabel("Attack Modification Techniques", fontsize=12)
    plt.ylabel("Bypass Rate (%) - Higher is Better Evasion", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.ylim(0, 110)
    plt.legend(title="Verification Vectors", loc="upper right", frameon=True)
    plt.grid(axis="y", linestyle="--", alpha=0.7)

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.1f}%",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="center",
                xytext=(0, 8),
                textcoords="offset points",
                fontsize=8,
                weight="semibold",
            )

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    plt.savefig(output_img_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved bypass comparison plot to {output_img_path}")


def plot_visual_comparison(sample_img_path: str, output_img_path: str) -> None:
    """Generates a 2x3 visual comparison plate for a sample image."""
    if not os.path.exists(sample_img_path):
        print(f"Sample image not found: {sample_img_path}")
        return

    orig = Image.open(sample_img_path).convert("RGB")
    images = [
        orig,
        GraphicalAttacks.gaussian_blur(orig, 5),
        GraphicalAttacks.gaussian_noise(orig, 25.0),
        AdvancedAttacks.frequency_domain_dct_attack(orig, keep_ratio=0.3),
        OptimizedDCTAttacks.adaptive_mid_frequency_filter(orig, keep_ratio=0.05, attenuation=0.25),
        OptimizedDCTAttacks.targeted_smooth_dct(orig, low_start=0.001, mid_end=0.05, attenuation=0.15),
    ]
    titles = [
        "(a) Original Reference",
        "(b) Gaussian Blur (k=5)",
        "(c) Gaussian Noise (std=25)",
        "(d) Standard DCT Band-Stop",
        "(e) Optimized Adaptive DCT",
        "(f) Targeted Smooth DCT",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, img, title in zip(axes.flatten(), images, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=12, pad=8)
        ax.axis("off")

    plt.suptitle("Visual Comparison of Watermark Removal Attacks", fontsize=16, weight="bold", y=0.98)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_img_path), exist_ok=True)
    plt.savefig(output_img_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved visual comparison plate to {output_img_path}")


def export_latex_table(summary_csv_path: str) -> None:
    """Prints a publication-ready LaTeX table from the unified summary CSV."""
    if not os.path.exists(summary_csv_path):
        print(f"Summary CSV not found: {summary_csv_path}")
        return

    df_latex = pd.read_csv(summary_csv_path)
    if "PSNR" in df_latex.columns:
        df_latex["PSNR"] = df_latex["PSNR"].apply(
            lambda x: f"{float(x):.2f}" if pd.notnull(x) and str(x).lower() != "inf" else "$\\infty$"
        )
    if "SSIM" in df_latex.columns:
        df_latex["SSIM"] = df_latex["SSIM"].apply(lambda x: f"{float(x):.4f}" if pd.notnull(x) else "N/A")

    for col in df_latex.columns:
        if "Bypass (%)" in col:
            df_latex[col] = df_latex[col].apply(lambda x: f"{float(x):.1f}\\%" if pd.notnull(x) else "-")

    latex_code = df_latex.to_latex(
        index=False,
        escape=False,
        caption="Quantitative evaluation of image modification attacks across reconstruction quality (PSNR/SSIM) and multi-vector watermark bypass metrics.",
        label="tab:watermark_benchmark",
    )
    print("\\begin{table*}[t]\n\\centering")
    print(latex_code.strip())
    print("\\end{table*}")


# =============================================================================
# CLI Entry Point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watermark Removal & Evaluation Benchmark")
    parser.add_argument(
        "--data-dirs",
        nargs="+",
        default=["data/openai", "data/synthid"],
        help="List of directories containing input watermarked images.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to save attacked images, metrics CSVs, and plots.",
    )
    parser.add_argument(
        "--include-diffusion",
        action="store_true",
        help="Enable Stable Diffusion (MarkNull) purification attack (requires GPU & diffusers).",
    )
    parser.add_argument(
        "--use-apis",
        action="store_true",
        help="Enable OpenAI and Gemini API semantic/provenance checks (requires API keys in env).",
    )
    parser.add_argument(
        "--sample-image",
        default=None,
        help="Optional path to a sample image for generating a 2x3 visual comparison plate.",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Print the final summary table in LaTeX format.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df_results = run_benchmark(
        directories=args.data_dirs,
        output_dir=args.output_dir,
        include_diffusion=args.include_diffusion,
        use_apis=args.use_apis,
    )

    if df_results is not None:
        raw_csv = os.path.join(args.output_dir, "metrics", "benchmark_results.csv")
        summary_csv = os.path.join(args.output_dir, "metrics", "unified_summary.csv")
        generate_unified_summary([raw_csv], summary_csv)
        plot_bypass_comparison(
            summary_csv, os.path.join(args.output_dir, "metrics", "multi_vector_bypass_comparison.png")
        )
        if args.latex:
            export_latex_table(summary_csv)

    if args.sample_image:
        plot_visual_comparison(
            args.sample_image, os.path.join(args.output_dir, "metrics", "visual_comparison_plate.png")
        )
