const fileInput = document.getElementById('fileInput')
const compressBtn = document.getElementById('compressBtn')
const origPreview = document.getElementById('origPreview')
const reconPreview = document.getElementById('reconPreview')
const kPerEl = document.getElementById('kPer')
const psnrMeanEl = document.getElementById('psnrMean')
const ssimMeanEl = document.getElementById('ssimMean')
const savedInfoEl = document.getElementById('savedInfo')
const kFixedInput = document.getElementById('kFixed')
const targetRatioInput = document.getElementById('targetRatio')
const downloadBtn = document.getElementById('downloadBtn')

compressBtn.addEventListener('click', async () => {
  if (!fileInput.files.length) { alert('Please select an image'); return }
  const file = fileInput.files[0]

  // preview original
  const reader = new FileReader()
  reader.onload = () => { origPreview.src = reader.result }
  reader.readAsDataURL(file)

  const form = new FormData()
  form.append('file', file)
  const mode = document.querySelector('input[name="mode"]:checked').value
  form.append('mode', mode)
  form.append('k_fixed', kFixedInput.value)
  form.append('target_ratio', targetRatioInput.value)

  compressBtn.disabled = true
  compressBtn.textContent = 'Compressing...'

  const res = await fetch('/api/compress', { method: 'POST', body: form })
  const data = await res.json()

  compressBtn.disabled = false
  compressBtn.textContent = 'Compress'

  if (data.error) {
    alert('Error: ' + (data.detail || data.error))
    return
  }

  // show recon image
  reconPreview.src = 'data:image/jpeg;base64,' + data.recon_b64
  downloadBtn.href = reconPreview.src
  downloadBtn.download = 'compressed.jpg'
  downloadBtn.classList.remove('hidden')

  // metrics
  kPerEl.textContent = data.k_per_channel.join(', ')
  psnrMeanEl.textContent = (data.metrics.psnr_mean || 0).toFixed(2)
  ssimMeanEl.textContent = (data.metrics.ssim_mean || 0).toFixed(4)
  savedInfoEl.textContent = `${data.saved_bytes} bytes (${data.saved_percent}%)`
})
