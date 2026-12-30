# FakeFaceDetect

Detection of AI-generated and manipulated face images, tested on generator families not seen in training (leave-one-generator-out, LOGO). The proposed model fuses CLIP ViT-L/14 features with frequency features through a gate. It is compared with MobileNet, three Xception settings and UnivFD, with tests for JPEG and social-media compression and skin-tone fairness.

Research project. A prediction from the app is a demonstration, not proof that an image is real or fake.

## Installation (Windows PowerShell, Python 3.11)

```powershell
git clone https://github.com/Bin-Bajah/FakeFaceDetect.git
cd FakeFaceDetect
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

The app needs the `app_data` and `outputs` folders, which are not in this repository. They come in a separate data package: unpack it into the project folder.

## Data download

Datasets are not included. Follow each licence.

| Source | Where |
|---|---|
| FF-GenAI | Kaggle: `argonautex/flickr-face-hq-and-genai-dataset-ff-genai` |
| DeepDetect-2025 | Kaggle: `ayushmandatta1/deepdetect-2025` |
| 140k Real and Fake Faces | Kaggle: `xhlulu/140k-real-and-fake-faces` |
| DeepFakeFace | Hugging Face: `OpenRL/DeepFakeFace` |
| FairFace | github.com/joojs/fairface |
| LivePortrait (makes the reenactments) | github.com/KwaiVGI/LivePortrait |

## Execution order

Feature extraction and training ran on Colab and Kaggle GPUs. Some scripts overwrite earlier files, so work on a copy.

| Step | Files |
|---|---|
| 1. Audit | `src/00_audit.py`, `src/00b_shortcut_audit.py` |
| 2. Reenactments | `src/01a_select_sources.py`, `notebooks/01a_liveportrait_kaggle.ipynb`, `src/00c_reenact_tables.py` |
| 3. Pool and splits | `src/01_build_pool.py` |
| 4. Skin tone | `src/02_skin_tone.py`, `src/02b_mst_label.py`, `src/02d_mst_annotator2.py`, `src/02e_mst_merge.py` (`02c` is not used) |
| 5. Variants and phone set | `src/03_make_variants.py`, `src/03b_select_phone_images.py`, `src/03c_pair_phone.py` |
| 6. Features and LOGO training | `notebooks/` (LOGO fusion training: `notebooke172f6f377_1_.ipynb`) |
| 7. Random split and reference protocol | `src/COLAB_cell1_random_split.py`, `src/COLAB_cell2_random_split_cnn.py`, `src/KAGGLE_reference.py` |
| 8. Metrics and statistics | `src/04_mobilenet_summary.py`, `src/05_cdi_dg.py`, `src/06_fairness.py`, `src/07_stats.py` |
| 9. Grad-CAM | `src/11_gradcam.py` |
| 10. Application | `app.py` |

Notes:

- Scripts `05`, `06` and `07` read the prediction zip files from your Downloads folder.
- `src/11_gradcam.py` joins the Colab cells that were run. The joined file itself has not been run.
- A live retraining run in the app does not exactly repeat the saved GPU run. Reported results come from the saved prediction files.
