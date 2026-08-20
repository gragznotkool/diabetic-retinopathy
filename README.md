# DR Detection — Streamlit Frontend

A browser UI for your Hybrid EfficientNet-B4 + ViT-Base/16 diabetic retinopathy
model: upload a fundus image, get the predicted DR grade, and view Grad-CAM,
ViT attention rollout, and SHAP explanations.

## 1. Get your trained checkpoint out of Colab

In your Colab notebook, after training finishes and `best_model.pth` is saved:

```python
from google.colab import files
files.download('best_model.pth')
```

This downloads the checkpoint to your computer. If you saved it to Google
Drive instead, just download it from Drive normally.

> The app expects either a plain `state_dict` (what `torch.save(model.state_dict(), 'best_model.pth')`
> produces) or a dict containing a `"model_state_dict"` / `"state_dict"` key.
> Both are handled automatically.

## 2. Install dependencies

Requires Python 3.9+. From this folder:

```bash
pip install -r requirements.txt
```

If you have a GPU and want faster inference, install the CUDA build of
PyTorch instead of the default (see https://pytorch.org/get-started/locally/).

## 3. Run it

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501` in your browser.

## 4. Use it

1. In the sidebar, upload your `best_model.pth` checkpoint.
2. Upload a fundus image (png/jpg/tiff).
3. Tick which explainability methods you want (Grad-CAM and attention
   rollout are fast; SHAP is slower — expect ~30–60s on CPU).
4. Click **Run prediction**.

You'll see the predicted DR grade (0–4), a confidence bar chart across all
five classes, and heatmap overlays for each enabled explainability method.

## Notes / things to double-check against your actual training setup

- **Image size**: set to 512×512, matching the shape test in your `model.py`
  (`torch.randn(2, 3, 512, 512)`). If your `idrid_preprocessor.ipynb` or
  `train.py` used a different input resolution, change `IMG_SIZE` in `app.py`.
- **Normalization**: currently standard ImageNet mean/std, since both
  backbones are `timm` models pretrained on ImageNet. If your `dataset_stats.json`
  (mentioned in your pipeline) has different per-channel mean/std, swap
  `NORM_MEAN` / `NORM_STD` in `app.py` to match — otherwise predictions may be
  slightly off from what you saw during training/validation.
- **Grad-CAM target layer**: hooks `model.eff.conv_head` (last conv layer of
  the EfficientNet-B4 branch before pooling). This is the standard choice for
  EfficientNet Grad-CAM.
- **Attention rollout**: uses a forward pre-hook on each ViT block's
  `attn.attn_drop` to capture post-softmax attention weights, then rolls them
  out across all 12 layers. `discard_ratio=0.9` filters low-attention noise —
  lower it if the resulting map looks too sparse.
- **SHAP**: uses `shap.GradientExplainer` with a zero-tensor background. This
  is a reasonable default but SHAP results are sensitive to the background
  distribution — for closer-to-paper results, replace the background with a
  handful of real training images instead of zeros.

## Deploying so others can use it (not just localhost)

Once it works locally, easiest options to share it:
- **Streamlit Community Cloud** (free): push this folder to a GitHub repo,
  connect it at share.streamlit.io. Note: you'd need to host the checkpoint
  file somewhere downloadable (e.g. Google Drive/HF Hub) rather than uploading
  it by hand each time, or bake it into the repo if it's small enough.
- **Hugging Face Spaces** (free, supports Streamlit): good if your checkpoint
  is large, since you can commit it directly to the Space's storage.
