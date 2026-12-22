# Cats vs Dogs — Classical Computer Vision

A comparative study of classical computer vision descriptors and machine learning classifiers for binary image classification.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Demo-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 1. Project Overview

This academic project investigates the effectiveness of classical
computer vision methods for distinguishing cats from dogs without
using deep learning.

Three feature extraction techniques are evaluated:

- **SIFT** — Scale-Invariant Feature Transform.
- **LBP** — Local Binary Patterns.
- **HOG** — Histogram of Oriented Gradients.

Each descriptor is combined with two classifiers:

- Support Vector Machine (SVM).
- Random Forest (RF).

The objective is to compare classification performance, computational
efficiency and robustness against image noise.

## 2. Dataset

The project uses a balanced subset of the
[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/).

| Dataset split | Cats | Dogs | Total |
|---|---:|---:|---:|
| Training | 1,000 | 1,000 | 2,000 |
| Testing | 500 | 500 | 1,000 |
| Total | 1,500 | 1,500 | 3,000 |

Images are converted to grayscale and resized to 128 × 128 pixels.

The dataset manifest is available in the [data directory](data/).

## 3. Methodology

```mermaid
flowchart TD
    A[Oxford-IIIT Pet Dataset] --> B[Image Preprocessing]
    B --> C[Train and Test Sets]
    C --> D[SIFT + Bag of Visual Words]
    C --> E[LBP]
    C --> F[HOG]
    D --> G[SVM / Random Forest]
    E --> G
    F --> G
    G --> H[Cross-Validation and Testing]
    H --> I[Performance Comparison]
    I --> J[Noise Robustness Analysis]
    I --> K[Interactive Prediction Demo]
```

## 4. Feature Extraction

| Descriptor | Main characteristics | Feature dimensions |
|---|---|---:|
| SIFT + BoVW | Local keypoints and visual patterns | 128 |
| LBP | Local texture patterns | 4,096 |
| HOG | Gradient orientations and shapes | 8,100 |

## 5. Experimental Results

Six descriptor-classifier combinations were evaluated using
cross-validation and an independent test set.

| Descriptor | Classifier | CV Accuracy | Test Accuracy | F1-score |
|---|---|---:|---:|---:|
| HOG | Random Forest | 69.40% | **71.30%** | 71.29% |
| LBP | SVM | **69.85%** | 70.60% | 70.59% |
| LBP | Random Forest | 69.10% | 70.00% | 70.00% |
| HOG | SVM | 64.45% | 66.40% | 66.40% |
| SIFT | Random Forest | 62.35% | 62.10% | 62.09% |
| SIFT | SVM | 57.35% | 59.20% | 59.15% |

### Accuracy Comparison

![Accuracy Comparison](results/accuracy_comparison.png)

### Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

### Misclassification Analysis

![Misclassified Images](results/misclassified_images.png)

### Key Findings

- HOG + Random Forest achieved the highest observed test accuracy
  of 71.30%.
- LBP + SVM achieved the highest cross-validation accuracy
  of 69.85%.
- LBP captures useful texture information for distinguishing pets.
- SIFT + BoVW performed less effectively in this experimental setup.
- All six combinations exceeded the balanced random baseline of 50%.

Detailed metrics and confusion matrices are available in
the [results directory](results/).

## 6. Robustness Analysis

The two leading models were evaluated under Gaussian
and Salt-and-Pepper noise.

| Noise | Level | LBP + SVM | HOG + RF |
|---|---:|---:|---:|
| Clean images | 0 | 70.6% | 71.3% |
| Gaussian | σ = 10 | 58.3% | 50.4% |
| Gaussian | σ = 20 | 54.8% | 50.1% |
| Gaussian | σ = 40 | 52.3% | 50.0% |
| Salt & Pepper | 1% | 70.1% | 70.9% |
| Salt & Pepper | 5% | 67.5% | 65.0% |
| Salt & Pepper | 10% | 64.7% | 61.4% |
| Salt & Pepper | 20% | 58.9% | 62.5% |

### Performance Under Noise

![Noise Robustness](results/noise_robustness.png)

LBP + SVM demonstrated greater resistance to Gaussian noise
at the tested nonzero noise levels. Both approaches showed
performance degradation under image corruption.

## 7. Interactive Application

A Gradio application allows users to upload an image
and obtain a classification prediction.

### Installation

```bash
git clone https://github.com/mohamedelidrissielbouzaidi-beep/cats-vs-dogs-classical-cv.git
cd cats-vs-dogs-classical-cv
python -m pip install -r requirements.txt
```

### Launch

```bash
python app.py
```

The application is designed for cat and dog images.
Reliable rejection of unrelated images is not guaranteed.

## 8. Repository Structure

```text
cats-vs-dogs-classical-cv/
├── data/
├── models/
├── notebooks/
├── results/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## 9. Technologies

- Python
- OpenCV
- NumPy
- Pandas
- Scikit-image
- Scikit-learn
- Matplotlib
- Seaborn
- Gradio
- Google Colab
- Git and GitHub

## 10. Limitations and Future Work

- Limited training dataset size.
- Sensitivity to noise, background and pose variations.
- Loss of color information through grayscale conversion.
- Feature fusion using LBP and HOG.
- Extended hyperparameter optimization.
- Comparison with convolutional neural networks.

## 11. Academic Context

**Author:** Mohamed EL-IDRISSI EL-BOUZAIDI

**Institution:** ENSIAS — Mohammed V University in Rabat

**Program:** Master's in Large Language Models and Advanced Computer Vision (GMLVOA)

**Course:** Fundamentals of Multimedia Data Processing

**Professor:** Prof. M. Rziza

**Academic Year:** 2026–2027

## 12. License and Acknowledgments

The project code is distributed under the MIT License.

Dataset images and annotations remain subject to the original
dataset's terms.

Dataset reference:

Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V.
Cats and Dogs. IEEE Conference on Computer Vision and
Pattern Recognition (CVPR), 2012.
