"""Fashion-MNIST CNN dashboard (Project 3): prediction demo + tuning, training and test results from MLflow."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps

HERE = Path(__file__).parent
RES = HERE / "results"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
MEAN, STD = 0.2860, 0.3530


class CNN(nn.Module):
    def __init__(self, c1, c2, fc, dropout):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c2 * 7 * 7, fc), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(fc, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@st.cache_resource
def load_model():
    ck = torch.load(HERE / "model.pt", map_location="cpu")
    model = CNN(ck["c1"], ck["c2"], ck["fc"], ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()                                  # dropout off for prediction
    return model


def predict(img, invert):
    img = ImageOps.fit(img.convert("L"), (28, 28))
    if invert:
        img = ImageOps.invert(img)
    x = torch.from_numpy(np.array(img)).float() / 255.0
    x = ((x - MEAN) / STD).unsqueeze(0).unsqueeze(0)      # (1, 1, 28, 28)
    with torch.no_grad():
        return torch.softmax(load_model()(x), dim=1)[0].numpy()


@st.cache_data
def load_results():
    path = RES / "results.json"
    return json.loads(path.read_text()) if path.exists() else None


st.set_page_config(page_title="Fashion-MNIST CNN", page_icon="👕", layout="wide")
st.title("Fashion-MNIST CNN: PyTorch + Optuna + MLflow")
results = load_results()

tab_pred, tab_tune, tab_train, tab_test, tab_about = st.tabs(
    ["Predict", "Tuning", "Training & overfitting", "Test results", "About"])

# ---------------- Predict ----------------
with tab_pred:
    samples = sorted((HERE / "samples").glob("*.png"))
    choice = st.selectbox("Try a sample test image", ["(none)"] + [p.stem for p in samples])
    upload = st.file_uploader("...or upload your own image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    invert = st.checkbox("Invert colours (tick for a dark item on a light background)")
    img = None
    if upload is not None:
        img = Image.open(upload)
    elif choice != "(none)":
        img = Image.open(HERE / "samples" / f"{choice}.png")
        invert = False
    if img is not None:
        probs = predict(img, invert)
        top = int(probs.argmax())
        c1, c2 = st.columns([1, 3])
        c1.image(img, width=160, caption="Input image")
        c2.subheader(f"Prediction: {CLASSES[top]} ({probs[top]:.1%})")
        c2.bar_chart(pd.Series(probs, index=CLASSES, name="probability"))
    else:
        st.info("Pick a sample or upload an image to get a prediction.")

# ---------------- Tuning ----------------
with tab_tune:
    if results is None:
        st.warning("results.json not found. Run export_results.py first.")
    else:
        df = pd.DataFrame(results["trials"])
        best = df.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Optuna trials", len(df))
        m2.metric("Best validation accuracy", f"{best['best_val_acc']:.2%}")
        m3.metric("Best trial", best["trial"])
        st.markdown("**Search ranges:** learning rate 1e-4 to 1e-2 (log), batch size 32/64/128, dropout 0.1 to 0.5, "
                    "fc units 64/128/256, conv filters c1 16/32 and c2 32/64. Each trial trains 5 epochs.")
        st.markdown("**Best values**")
        st.json({k: (round(float(v), 5) if isinstance(v, float) else v)
                 for k, v in best.items() if k not in ("trial", "best_val_acc")})
        st.markdown("**All trials (sorted by validation accuracy)**")
        st.dataframe(df, use_container_width=True)
        p1, p2 = st.columns(2)
        p1.markdown("Learning rate vs validation accuracy")
        p1.scatter_chart(df, x="lr", y="best_val_acc")
        p2.markdown("Dropout vs validation accuracy")
        p2.scatter_chart(df, x="dropout", y="best_val_acc")

# ---------------- Training & overfitting ----------------
with tab_train:
    if results is None:
        st.warning("results.json not found. Run export_results.py first.")
    else:
        for key, title, tag in [("baseline", "Baseline (no dropout, no weight decay, no early stopping)", "baseline"),
                                ("final", "Final model (dropout + weight decay + early stopping)", "final")]:
            run = results[key]
            st.subheader(title)
            h = run["history"]
            curves = pd.DataFrame({"train loss": h["train_loss"], "validation loss": h["val_loss"]})
            curves.index = range(1, len(curves) + 1)
            a, b = st.columns([2, 1])
            a.line_chart(curves)
            b.metric("Epochs run", len(curves))
            b.metric("Test accuracy", f"{run['test_acc']:.2%}")
            b.metric("Final train loss / val loss", f"{h['train_loss'][-1]:.3f} / {h['val_loss'][-1]:.3f}")
        st.info("In the baseline, training loss keeps falling while validation loss rises: overfitting. "
                "Dropout, weight decay and early stopping (restoring the best validation weights) reduce it.")

# ---------------- Test results ----------------
with tab_test:
    if results is None:
        st.warning("results.json not found. Run export_results.py first.")
    else:
        st.metric("Final model test accuracy (10,000 unseen images)", f"{results['final']['test_acc']:.2%}")
        cm = RES / "final_confusion_matrix.png"
        sp = RES / "final_sample_predictions.png"
        rep = RES / "classification_report.txt"
        c1, c2 = st.columns(2)
        if cm.exists():
            c1.image(str(cm), caption="Confusion matrix (test set)")
        if sp.exists():
            c2.image(str(sp), caption="Sample predictions (green = correct, red = wrong)")
        if rep.exists():
            st.markdown("**Classification report**")
            st.code(rep.read_text())
        st.caption("Shirt, T-shirt/top, Pullover and Coat are confused most because they look alike.")

# ---------------- About ----------------
with tab_about:
    st.markdown("""
**Data:** Fashion-MNIST (Zalando Research), loaded through torchvision. 60,000 training images split into 54,000 train and 6,000 validation; the official 10,000 test images are used once at the end.

**Model:** CNN with 2 convolution blocks (Conv, ReLU, MaxPool), a fully connected layer with dropout, and 10 output logits. Loss: CrossEntropyLoss. Optimizer: Adam.

**Tracking:** every Optuna trial and the final runs are logged in MLflow (parameters, per-epoch metrics, figures, and the final model).

**Code:** see the GitHub repository for `common.py`, `tune.py`, `final_train.py` and `predict.py`.
""")