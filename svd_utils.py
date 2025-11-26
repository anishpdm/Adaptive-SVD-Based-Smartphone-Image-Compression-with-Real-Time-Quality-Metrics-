# svd_utils.py
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import cv2
import io
import base64

def image_to_array(img: Image.Image) -> np.ndarray:
    return np.array(img).astype(np.float32)

def array_to_image(arr: np.ndarray) -> Image.Image:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def svd_compress_rgb(img_array: np.ndarray, k_per_channel) -> np.ndarray:
    """
    img_array: H x W x 3 (float32)
    k_per_channel: list/tuple of 3 ints
    """
    H, W, C = img_array.shape
    out = np.zeros_like(img_array)
    for ch in range(C):
        channel = img_array[..., ch]
        # compute SVD (economy)
        U, S, Vt = np.linalg.svd(channel, full_matrices=False)
        k = min(len(S), int(k_per_channel[ch]))
        Uk = U[:, :k]
        Sk = np.diag(S[:k])
        Vtk = Vt[:k, :]
        recon = Uk @ Sk @ Vtk
        out[..., ch] = recon
    return out

def select_k_adaptive(img_array: np.ndarray, target_ratio=0.1, k_min=5, k_max=None):
    """
    Heuristic mapping from channel texture to k.
    target_ratio: fraction of min(H,W) to use as base.
    """
    H, W, C = img_array.shape
    if k_max is None:
        k_max = min(H, W)
    ks = []
    for ch in range(C):
        channel = img_array[..., ch].astype(np.uint8)
        # variance of Laplacian as texture measure
        lap = cv2.Laplacian(channel, cv2.CV_64F)
        var = float(np.var(lap))
        # normalize to 0..1 with soft scaling
        norm = var / (var + 1000.0)
        base_k = max(int(target_ratio * min(H, W)), k_min)
        k = int(base_k + norm * (k_max - base_k))
        k = max(k_min, min(k, k_max))
        ks.append(k)
    return ks

def compute_metrics(orig_arr: np.ndarray, recon_arr: np.ndarray):
    orig = np.clip(orig_arr, 0, 255).astype(np.uint8)
    recon = np.clip(recon_arr, 0, 255).astype(np.uint8)

    psnr_vals = []
    ssim_vals = []
    for ch in range(orig.shape[2]):
        try:
            psnr_vals.append(psnr(orig[..., ch], recon[..., ch], data_range=255))
        except Exception:
            psnr_vals.append(float('nan'))
        try:
            ssim_vals.append(ssim(orig[..., ch], recon[..., ch], data_range=255))
        except Exception:
            ssim_vals.append(float('nan'))

    # >>> FIXED PART <<<
    diff = orig.astype(np.float32) - recon.astype(np.float32)
    diff = diff.reshape(-1)  # flatten
    fro_error = float(np.sqrt(np.sum(diff * diff)))

    return {
        'psnr_per_channel': psnr_vals,
        'psnr_mean': float(np.nanmean(psnr_vals)),
        'ssim_per_channel': ssim_vals,
        'ssim_mean': float(np.nanmean(ssim_vals)),
        'frobenius_error': fro_error
    }


def pil_to_base64(img: Image.Image, format='JPEG', quality=90):
    buf = io.BytesIO()
    img.save(buf, format=format, quality=quality)
    b = buf.getvalue()
    return base64.b64encode(b).decode('utf-8'), len(b)
