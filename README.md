# Deep Learning Lab 2 — CNN Experiments on the Deserialization Engine

> **Educational Project Notice:** University laboratory work created for educational and demonstration purposes (not a production or pet project).

## Overview

Extends the shared **YAML/Pydantic Keras deserialization engine** from `lab-1` to **Convolutional Neural Networks (CNNs)** and image classification experiments (`exp_1`–`exp_11`).

### Key Additions on `lab-2`
- `layers.py`, `process.py` — Extended deserialization registry with CNN and image preprocessing classes.
- `dataset.py` — Image dataset loading pipeline (`dataset/` is excluded via `.gitignore`).
- `augmentations.py` — Deserializable Keras data augmentation layers.
- `transfer.py` — Transfer learning backbone wrappers.
- `Dockerfile` — Containerized JupyterLab environment.
