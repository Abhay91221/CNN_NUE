# NEU Steel Defect Inspector
A CNN that classifies six hot-rolled steel surface defects, served with Streamlit.
**Test accuracy: 88.1%** on 360 images not used in training.

## Run locally (Python 3.12)
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and push this folder. The model is over 25 MB, so use
   git or GitHub Desktop, not the website upload.

        git init && git add . && git commit -m "Steel defect inspector"
        git branch -M main
        git remote add origin https://github.com/YOUR_NAME/neu-steel-inspector.git
        git push -u origin main

2. At share.streamlit.io choose Create app, select the repository and `app.py`.
3. Under Advanced settings pick Python 3.12, then Deploy.

## Retrain (optional)
    pip install -r requirements-train.txt
    python train.py --npz neu_preprocessed.npz

## Limitations
Scratches and inclusion are the hardest classes (recall 72% and 68%). The model
cannot recognise defect-free steel or unrelated images.

Data: NEU surface defect database, Northeastern University, China.

## Resume entry
**Steel Surface Defect Classification** (Python, TensorFlow, Streamlit)
- Trained a CNN on 1,800 NEU images to classify 6 defect types, with 88% test accuracy.
- Built a Streamlit app with image upload, confidence scores and CSV export.
