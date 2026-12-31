"""Train the CNN: python train.py --npz neu_preprocessed.npz
Run it again to continue if it was interrupted.
"""
import argparse, json, time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--minutes", type=float, default=1e9)
args = ap.parse_args()
HERE = Path(__file__).parent
CKPT, STATE = HERE / "checkpoint.keras", HERE / "state.json"
classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

d = np.load(args.npz)
X_train, X_val, X_test = (d[k].astype("float32") / 255.0 for k in ("X_train", "X_val", "X_test"))
y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
assert [str(c) for c in d["classes"]] == classes
for y in (y_train, y_val, y_test):
    assert len(np.unique(y)) == 6, "labels are broken: re-run the preprocessing notebook"

keras.utils.set_random_seed(42)
if CKPT.exists():
    model = keras.models.load_model(CKPT)
    s = json.loads(STATE.read_text())
else:
    model = keras.Sequential([keras.Input((200, 200, 1))])
    for f in (32, 64, 128):
        model.add(layers.Conv2D(f, 3, activation="relu"))
        model.add(layers.MaxPooling2D())
    for layer in (layers.Flatten(), layers.Dense(128, activation="relu"),
                  layers.Dropout(0.5), layers.Dense(6, activation="softmax")):
        model.add(layer)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    s = {"best": 1e9, "wait": 0, "history": {k: [] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}}

out = HERE / "model"
out.mkdir(exist_ok=True)
best = out / "neu_defect_cnn.keras"
start = time.time()
while s["wait"] < 6 and len(s["history"]["loss"]) < 30:
    if time.time() - start > args.minutes * 60:
        raise SystemExit("paused")
    h = model.fit(X_train, y_train, validation_data=(X_val, y_val), batch_size=32, verbose=0).history
    for k in s["history"]:
        s["history"][k].append(h[k][0])
    print(len(s["history"]["loss"]), {k: round(v[0], 3) for k, v in h.items()}, flush=True)
    if h["val_loss"][0] < s["best"]:
        s["best"], s["wait"] = h["val_loss"][0], 0
        clean = keras.models.clone_model(model)
        clean.set_weights(model.get_weights())
        clean.save(best)
    else:
        s["wait"] += 1
    model.save(CKPT)
    STATE.write_text(json.dumps(s))

keras.models.load_model(best, compile=False).save(best)  # drop optimizer state
pred = keras.models.load_model(best, compile=False).predict(X_test, verbose=0).argmax(1)
metrics = {"test_accuracy": float((pred == y_test).mean()), "history": s["history"],
           "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
           "report": classification_report(y_test, pred, target_names=classes, output_dict=True)}
(out / "metrics.json").write_text(json.dumps(metrics))
(HERE / "samples").mkdir(exist_ok=True)
for c, name in enumerate(classes):  # one unseen test image per class for the demo
    img = d["X_test"][y_test == c][0].squeeze()
    Image.fromarray(img).save(HERE / "samples" / f"{name}.png")
CKPT.unlink()
STATE.unlink()
print("DONE test accuracy", metrics["test_accuracy"])
