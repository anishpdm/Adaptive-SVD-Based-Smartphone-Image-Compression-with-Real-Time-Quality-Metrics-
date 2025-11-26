# app.py
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import io
import os

from svd_utils import image_to_array, array_to_image, select_k_adaptive, svd_compress_rgb, compute_metrics, pil_to_base64

app = Flask(__name__, static_folder='static', template_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB upload limit

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)

@app.route('/api/compress', methods=['POST'])
def compress_image():
    if 'file' not in request.files:
        return jsonify({'error': 'no file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'no selected file'}), 400

    mode = request.form.get('mode', 'adaptive')
    k_fixed = request.form.get('k_fixed')
    target_ratio = float(request.form.get('target_ratio', 0.08))
    quality = int(request.form.get('quality', 90))

    contents = file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception as e:
        return jsonify({'error': 'invalid image', 'detail': str(e)}), 400

    orig_arr = image_to_array(img)
    H, W, C = orig_arr.shape

    if mode == 'fixed' and k_fixed:
        k_per_channel = [int(k_fixed)] * 3
    else:
        k_per_channel = select_k_adaptive(orig_arr, target_ratio=target_ratio, k_min=5, k_max=min(H, W))

    recon_arr = svd_compress_rgb(orig_arr, k_per_channel)
    recon_img = array_to_image(recon_arr)

    metrics = compute_metrics(orig_arr, recon_arr)
    orig_b64, orig_size = pil_to_base64(img, quality=quality)
    recon_b64, recon_size = pil_to_base64(recon_img, quality=quality)

    saved = orig_size - recon_size
    saved_percent = round((saved / orig_size) * 100, 2) if orig_size > 0 else 0

    resp = {
        'k_per_channel': k_per_channel,
        'metrics': metrics,
        'orig_b64': orig_b64,
        'recon_b64': recon_b64,
        'orig_size_bytes': orig_size,
        'recon_size_bytes': recon_size,
        'saved_bytes': saved,
        'saved_percent': saved_percent,
    }
    return jsonify(resp)

if __name__ == '__main__':
    # Development server
    app.run(host='0.0.0.0', port=8000, debug=True)
