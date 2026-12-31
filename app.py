import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent
PARTS = [ROOT / "model/model.part1", ROOT / "model/model.part2"]
METRICS = ROOT / "model/metrics.json"
# name: (description, mean pixel, std) - statistics from the EDA notebook
CLASSES = {
    "crazing": ("Network of fine surface cracks.", 141.1, 28.7),
    "inclusion": ("Foreign material embedded in the steel surface.", 106.4, 33.9),
    "patches": ("Irregular areas that differ from the surrounding surface.", 132.5, 43.1),
    "pitted_surface": ("Small cavities spread over the surface.", 176.7, 49.3),
    "rolled-in_scale": ("Mill scale pressed into the steel during rolling.", 117.9, 24.6),
    "scratches": ("Linear marks from mechanical contact.", 95.1, 29.1),
}
NAMES = list(CLASSES)
label = lambda n: n.replace("_", " ").capitalize()

st.set_page_config(page_title="NEU Steel Defect Inspector", page_icon="🔩", layout="wide")
st.markdown("""<style>
.hero{background:repeating-linear-gradient(90deg,#1B2A38 0 3px,#203141 3px 5px);
color:#F5F7F9;padding:2.2rem 2rem;border-bottom:6px solid #C2410C;margin-bottom:1rem}
.hero h1{color:#fff;padding:0;font-stretch:condensed}.hero p{margin:.6rem 0 0;max-width:62ch}
</style><div class="hero"><h1>NEU Steel Defect Inspector</h1>
<p>A convolutional neural network that sorts hot-rolled steel strip surface images
into six defect types.</p></div>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    from tensorflow import keras
    # The model is stored in two parts so each fits GitHub's 25 MB web upload limit
    path = Path(tempfile.gettempdir()) / "neu_defect_cnn.keras"
    path.write_bytes(b"".join(p.read_bytes() for p in PARTS))
    return keras.models.load_model(path, compile=False)


inspect, data, results, about = st.tabs(["Inspect an image", "Dataset", "Model and results", "About"])

with inspect:
    if not all(p.exists() for p in PARTS):
        st.error("Model files are missing: model/model.part1 and model/model.part2")
    else:
        files = st.file_uploader("Upload steel surface images", ["jpg", "jpeg", "png", "bmp"],
                                 accept_multiple_files=True)
        sample = st.selectbox("Or try an unseen test image", NAMES, index=None, format_func=label,
                              placeholder="Choose a sample")
        if not files and sample:
            files = [ROOT / "samples" / f"{sample}.png"]
        rows = []
        for f in files or []:
            try:
                img = Image.open(f).convert("L").resize((200, 200), Image.NEAREST)
            except OSError:
                st.error(f"{f.name} could not be read. Upload a valid image file.")
                continue
            x = np.asarray(img, dtype="float32")[None, ..., None] / 255.0
            p = load_model().predict(x, verbose=0)[0]
            i = int(p.argmax())
            left, right = st.columns([1, 2])
            left.image(img, caption=f.name, width=280)
            right.subheader(label(NAMES[i]))
            right.write(CLASSES[NAMES[i]][0])
            right.metric("Model confidence", f"{p[i]:.1%}")
            if p[i] < 0.7:
                right.warning("Low confidence. Check this image manually.")
            right.bar_chart(pd.DataFrame({"Probability": p}, index=[label(n) for n in NAMES]),
                            horizontal=True)
            rows.append({"file": f.name, "prediction": NAMES[i], "confidence": round(float(p[i]), 4)})
        if rows:
            st.download_button("Download results (CSV)", pd.DataFrame(rows).to_csv(index=False),
                               "inspection_results.csv", "text/csv")
        st.caption("The model always picks one of the six classes, so it cannot detect defect-free "
                   "steel or unrelated images.")

with data:
    a, b, c, d = st.columns(4)
    a.metric("Images", "1,800")
    b.metric("Classes", "6")
    c.metric("Image size", "200 × 200")
    d.metric("Per class", "300")
    st.write("Split: 1,152 training, 288 validation and 360 test images. All classes are balanced.")
    table = pd.DataFrame([(label(n), *v) for n, v in CLASSES.items()],
                         columns=["Defect", "Description", "Mean intensity", "Std of mean"])
    st.dataframe(table, hide_index=True)
    st.subheader("Average brightness by class")
    st.bar_chart(table.set_index("Defect")["Mean intensity"])

with results:
    st.write("Three blocks of convolution and max pooling (32, 64, 128 filters), a 128-unit dense "
             "layer, 50% dropout and a 6-way softmax. About 8.76 million parameters, trained with "
             "Adam and early stopping.")
    if not METRICS.exists():
        st.info("Results appear here after you run train.py.")
    else:
        m = json.loads(METRICS.read_text())
        st.metric("Test accuracy", f"{m['test_accuracy']:.2%}")
        h = pd.DataFrame(m["history"])
        l, r = st.columns(2)
        l.line_chart(h[["accuracy", "val_accuracy"]], x_label="Epoch")
        r.line_chart(h[["loss", "val_loss"]], x_label="Epoch")
        st.subheader("Confusion matrix (rows are true classes)")
        names = [label(n) for n in NAMES]
        st.dataframe(pd.DataFrame(m["confusion_matrix"], index=names, columns=names))
        st.subheader("Per-class scores")
        st.dataframe(pd.DataFrame({label(n): m["report"][n] for n in NAMES}).T.round(3))

with about:
    st.write("An end-to-end computer vision project: exploratory analysis, preprocessing, CNN "
             "training and deployment with Streamlit, using the NEU surface defect dataset "
             "from Northeastern University, China.")
    st.write("Built with Python, TensorFlow/Keras, scikit-learn, pandas and Streamlit.")
