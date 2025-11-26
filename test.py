# Frobenius Reconstruction Error
diff = orig.astype(np.float32) - recon.astype(np.float32)
diff = diff.reshape(-1)
fro_error = float(np.sqrt(np.sum(diff * diff)))

# SSIM and PSNR provided via skimage.metrics
psnr_val = psnr(orig, recon, data_range=255)