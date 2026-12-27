# DermaScope

A skin lesion classifier built with EfficientNetB0 and the public HAM10000 dataset, with a Streamlit app.

**[Try the live app](https://dermascope-vcman29s26njwnhfcw6fkd.streamlit.app/)** (if it's asleep, press the wake button and wait a moment)

**This is a research project, not a medical device. Don't use it to diagnose anything.**

## Results
Held-out HAM10000 test set, 1,484 images, using the model and preprocessing in the app:

| Metric | Value |
|---|---|
| Macro AUC (7 classes) | 0.936 |
| Accuracy | 78.0% |
| Melanoma recall | 58.6% |
| Basal cell carcinoma recall | 79.2% |

Source: `training/verify_model/outputs/verification_metrics.csv`.

## Known limits
- It misses about 41% of melanomas in the test set.
- HAM10000 is mostly lighter skin. Performance on darker skin is unverified.
- The check that rejects non-skin photos also wrongly rejects about 4% of melanomas and 27% of vascular lesions.

## Run it
```bash
cd dermascope
pip install -r requirements.txt
streamlit run skin_cancer_app.py
```

## What's here
- `dermascope/`: the app, the model and sample images
- `training/`: training, verification and image-check notebooks with their outputs
- `scripts/`: evaluation script for the demo images
- `docs/`: "Can you beat the AI?", a 10-picture quiz using the model's real outputs. It's a plain web page: open `docs/index.html`

## How it was built
Built with AI coding help (Claude), which is credited in the commit history.

## Data
HAM10000: Tschandl, Rosendahl and Kittler, *Scientific Data* 5, 180161 (2018), CC BY-NC 4.0.
