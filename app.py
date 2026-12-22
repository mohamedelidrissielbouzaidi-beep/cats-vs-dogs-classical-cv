
import os
import cv2
import gradio as gr
import numpy as np
import joblib

from pathlib import Path
from skimage.feature import local_binary_pattern, hog

# Model configuration
MODEL_DIR = Path(os.environ.get(
    "PET_MODEL_DIR",
    str(Path(__file__).resolve().parent / "models")
))

lbp_model = joblib.load(MODEL_DIR / "lbp_svm.joblib")
hog_model = joblib.load(MODEL_DIR / "hog_rf.joblib")

CLASS_NAMES = {0: "Dog", 1: "Cat"}


def preprocess(image):

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape

    interpolation = (
        cv2.INTER_AREA
        if h >= 128 and w >= 128
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        gray, (128, 128),
        interpolation=interpolation
    )


def extract_lbp(image):

    lbp = local_binary_pattern(
        image, 8, 1, method="default"
    )[1:-1, 1:-1]

    features = []

    for row in np.array_split(lbp, 4, axis=0):

        for block in np.array_split(row, 4, axis=1):

            hist, _ = np.histogram(
                block.ravel(),
                bins=256,
                range=(0, 256)
            )

            hist = hist.astype(np.float32)
            hist /= hist.sum()

            features.append(hist)

    features = np.concatenate(features)

    return features / features.sum()


def extract_hog(image):

    return hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    ).astype(np.float32)


def predict(image):

    if image is None:
        raise gr.Error("Please upload an image.")

    processed = preprocess(image)

    lbp_features = extract_lbp(processed).reshape(1, -1)
    hog_features = extract_hog(processed).reshape(1, -1)

    lbp_prediction = lbp_model.predict(lbp_features)[0]
    hog_prediction = hog_model.predict(hog_features)[0]

    return (
        CLASS_NAMES[lbp_prediction],
        CLASS_NAMES[hog_prediction],
        processed
    )


demo = gr.Interface(
    fn=predict,

    inputs=gr.Image(
        type="numpy",
        image_mode="RGB",
        label="Upload a cat or dog image"
    ),

    outputs=[
        gr.Textbox(label="LBP + SVM Prediction"),
        gr.Textbox(label="HOG + RF Prediction"),
        gr.Image(label="Preprocessed Image — 128x128")
    ],

    title="Cats vs Dogs — Classical Computer Vision",

    description=(
        "ENSIAS | Master GMLVOA | Mohamed EL-IDRISSI EL-BOUZAIDI. "
        "Compare predictions from two classical computer vision models."
    )
)

if __name__ == "__main__":
    demo.launch()
