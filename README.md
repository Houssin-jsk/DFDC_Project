# DFDC_Project

Deepfake Detection Challenge project with CNN models, implemented in TensorFlow/Keras.

## 🚀 Quick start on Google Colab

Click the badge below to open the notebook directly in Colab with a GPU runtime.  The notebook has been refactored to run end‑to‑end without any manual path editing or file uploads.  A setup cell installs dependencies from `requirements.txt`, defines the project directories and optionally mounts your Google Drive.  A unified data loader will fetch a sample or full dataset from Kaggle, Hugging Face or Zenodo based solely on code parameters.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Houssin-jsk/DFDC_Project/blob/main/DFDC_CNN.ipynb)

### How to run on Colab

1. In Colab select **Runtime → Change runtime type** and choose a **GPU** accelerator.  Then click **Run all**.
2. The **setup** cell installs missing Python packages and creates the following folders:
   - `PROJECT_DIR` (default `/content/DFDC_Project` or `/content/drive/MyDrive/DFDC_Project` when mounting Google Drive)
   - `DATA_DIR` for storing downloaded videos and `metadata.json`
   - `MODELS_DIR` for model checkpoints
   - `LOGS_DIR` for CSVs and training logs.
3. In the **Data fetch** cell choose the `SOURCE` from one of:
   - `kaggle_train_sample` — download the official DFDC sample set from Kaggle.
   - `kaggle_part` — download a numbered DFDC train part (set `PART_INDEX=0..49`).
   - `hf_deepfakeface` — download the DeepFakeFace dataset from Hugging Face.
   - `hf_whab_deepfake` — download the Whab/deepfake dataset from Hugging Face.
   - `zenodo_deepfaketimit` — download the DeepfakeTIMIT dataset from Zenodo.
   If downloading from Kaggle you can either supply `KAGGLE_USERNAME`/`KAGGLE_KEY` in the notebook parameters or set them as environment variables before running.  The script writes your token to `~/.kaggle/kaggle.json` automatically.  **Never commit your Kaggle API key or any downloaded data to this repository.**
4. After the dataset is fetched the notebook will automatically detect the folder containing `metadata.json` and videos.  Run the remaining cells to extract frames, train the CNN model and evaluate it.  The training pipeline uses `ModelCheckpoint`, `ReduceLROnPlateau` and `EarlyStopping` callbacks and saves the best model to `MODELS_DIR/best_model.keras`.  A small smoke test at the end loads one video from the dataset, performs inference and prints the probability.

For more details see the notebook itself.
