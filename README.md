# Speech Emotion Recognition

A machine learning notebook exploring emotion classification from speech audio using the RAVDESS emotional speech dataset.

## Notebook workflow

The notebook covers:
- Loading the RAVDESS audio dataset.
- Mapping dataset labels to emotion classes such as neutral, calm, happy, sad, angry, fearful, disgust, and surprise.
- Loading and inspecting WAV audio with librosa.
- Extracting Mel-frequency cepstral coefficients (MFCCs) as audio features.
- Preparing data and training a neural-network model using convolutional and recurrent layers.
- Evaluating classification results with a confusion matrix and classification report.

## Technology

- Python
- librosa and soundfile
- NumPy and pandas
- Matplotlib and seaborn
- scikit-learn
- TensorFlow / Keras
- joblib

## Getting started

The notebook was authored for a hosted notebook environment and downloads the RAVDESS dataset with KaggleHub.

Install the core packages:

```bash
pip install librosa seaborn joblib soundfile kagglehub tensorflow scikit-learn
```

Then open `codealpha.ipynb` in Jupyter or Google Colab, configure dataset access, and run the cells in order.

## Repository contents

- `codealpha.ipynb` — data loading, audio exploration, feature extraction, model training, and evaluation.

## Scope

This repository is an experimental notebook project. Treat reported results as specific to the dataset split and notebook run; retrain and evaluate the model before using it in another setting.
