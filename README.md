<h1 align="center">Applied Deep Learning Projects</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/YOLOv8-blue?style=for-the-badge" alt="YOLOv8" />
  <img src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=Kaggle&logoColor=white" alt="Kaggle" />
</p>

> A collection of applied deep learning systems addressing complex real-world data distributions. This repository contains the complete implementation, training, and evaluation pipelines for Automated Waste Detection (Computer Vision) and Urdu Poetry Generation (Natural Language Processing).

## 🔥 Key Technical Implementations

* **Automated Waste Detection (TACO Dataset):**
  * Tackled severe class imbalance across the complex Trash Annotations in Context (TACO) dataset.
  * **Object Detection:** Fine-tuned YOLOv8-Small architectures, applying Test Time Augmentation (TTA) to boost `mAP@50` by 17%.
  * **Semantic Segmentation:** Built a custom **Attention Res-U-Net** from scratch, utilizing a hybrid loss landscape (`Focal Loss + Dice Loss`) to successfully delineate intricate shapes of waste objects against noisy environmental backgrounds.
* **Low-Resource Language Modeling (Urdu Poetry):**
  * Built character-level and word-level autoregressive models to generate structurally coherent Urdu poetry.
  * Conducted a rigorous One-Factor-At-A-Time (OFAT) hyperparameter study across 50 discrete network configurations.
  * Statistically proved that optimized LSTM networks outperform raw Transformer encodings on severely constrained, low-resource linguistic datasets.

---

## 🏗️ Repository Architecture

```text
📦 Applied-Deep-Learning-Projects
 ┣ 📂 notebooks                                 
 ┃ ┣ 📜 01_Automated_Waste_Detection_TACO.ipynb     # YOLOv8 & Attention Res-U-Net
 ┃ ┣ 📜 02_Urdu_Poetry_Basic_Training.ipynb         # RNN/LSTM Initial baselines
 ┃ ┣ 📜 03_Urdu_Poetry_Hyperparameter_Tuning.ipynb  # Comprehensive OFAT evaluations
 ┃ ┗ 📜 04_Urdu_Poetry_Generation.ipynb             # Final optimized poetry sampling
 ┣ 📂 docs                                    
 ┃ ┣ 📜 Waste_Detection_Report.pdf                  # CV metrics and TTA ablation findings
 ┃ ┣ 📜 dlp_report_Q2.pdf                           # Final NLP architectural report
 ┃ ┗ 📜 research.pdf                                
 ┣ 📂 data                                          # Evaluation traces, charts, and YOLO models
 ┣ 📜 .gitignore
 ┗ 📜 README.md
```

## 🚀 Quick Start (Running Notebooks)

1. **Environment Setup:** Ensure you have the `ultralytics` package and `torch` correctly installed.
   ```bash
   pip install ultralytics torch torchvision albumentations "numpy<2.0"
   ```
2. **Launch Jupyter:**
   ```bash
   jupyter notebook notebooks/01_Automated_Waste_Detection_TACO.ipynb
   ```
3. **Execution:** The notebooks handle dataset downloading (TACO subset and raw Urdu text corpus) dynamically to ensure reproducible metric scaling without needing static data caching.

---
*Created by [Muhammad Mahad Khan](https://github.com/Mahad811)*
