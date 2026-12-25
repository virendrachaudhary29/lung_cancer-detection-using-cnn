# Lung Cancer Image Classification

An educational deep-learning prototype for classifying uploaded chest imaging files using a trained convolutional neural network and a Streamlit interface.

**This is a learning project, not a clinically validated diagnostic system. Do not use its output for medical decisions.**

## What the project demonstrates

- Image upload and preprocessing to a grayscale, 256 × 256 input.
- Inference with a saved TensorFlow/Keras model.
- Three model label outputs: Benign, Malignant and Normal.
- Display of the predicted class and the model's maximum predicted score.

The score is a model output, not a calibrated probability that a person has cancer. Dataset provenance, training evaluation and external clinical validation must be established before making performance claims.

## Repository structure

- `streamlit_app.py` — application entry point and image inference workflow
- `model/` — saved model artifacts
- `cancer_nb.ipynb` — training/experiment notebook
- `testing.ipynb` — exploratory testing notebook
- `requirements.txt` — original experiment dependencies

## Local demo

A compatible Python environment is required for the saved model. The original dependencies specify TensorFlow 2.13. Python 3.10 is a reasonable starting point.

```bash
git clone https://github.com/virendrachaudhary29/lung_cancer-detection-using-cnn.git
cd lung_cancer-detection-using-cnn
python -m venv .venv
```

After activating the environment, install the minimal application dependencies rather than overlapping OpenCV variants in the original research environment:

```bash
python -m pip install "tensorflow==2.13.0" "numpy==1.24.3" "opencv-python-headless==4.8.0.74" "streamlit<2"
python -m streamlit run streamlit_app.py
```

The demo expects `model/cancer_model.h5`. These instructions are based on the repository source and have not been verified end-to-end in a fresh environment. Use only non-sensitive, appropriately licensed example images.

## Portfolio next steps

- Document the training dataset, its license and image modality.
- Publish a reproducible train/validation/test split and evaluation metrics (including per-class performance).
- Add validation for missing models and malformed uploads.
- Test inference with synthetic or appropriately licensed examples and document reproducible dependency setup.
- Show an application screenshot and clearly label all output as experimental.
