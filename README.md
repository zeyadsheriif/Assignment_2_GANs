# Dates Generator: Conditional Sequence-to-Sequence Modeling
**DSAI 490 - Assignment 2**

## 📖 Project Overview
This project implements deep generative models to produce synthetic, valid dates based on a set of input conditions. Given constraints such as a specific day, month, leap year status, and decade, the models generate a matching date in the `dd-mm-yyyy` format.

Because multiple valid dates can exist for a single set of conditions, this is formulated as a **generative Sequence-to-Sequence (Seq2Seq)** problem rather than a standard classification task.

---

## 🧠 Problem Formulation & Tokenization
To effectively learn the structure of dates rather than memorizing strings, the problem utilizes a custom character-level tokenization strategy:

- **Input (Conditions):** Tokenized into discrete condition embeddings (e.g., `[WED]`, `[JAN]`, `[False]`, `[180]`).
- **Output (Date):** Tokenized character-by-character (digits `0-9` and hyphens `-`), wrapped by `<SOS>` and `<EOS>` tokens.

To address the inherent **data imbalance** in the provided dataset (e.g., leap years appear less frequently), inverse-frequency class weighting is computed dynamically and applied to the Cross-Entropy loss function during training.

---

## 🏗️ Models Implemented
The repository includes **five** distinct neural network architectures (exceeding the minimum requirement of four):

1. **Transformer (Outside Course):** Autoregressive multi-head self-attention model with positional encoding.
2. **Seq2Seq LSTM (Outside Course):** Classic encoder-decoder architecture using 2-layer LSTMs.
3. **Conditional VAE (Course):** Variational Autoencoder using GRUs and the reparameterization trick to map conditions to a probabilistic latent space (`z`).
4. **Conditional AE (Course):** Deterministic Autoencoder compressing conditions into a fixed continuous latent vector.
5. **Conditional GAN (Course):** Adversarial architecture with a GRU-based generator and discriminator, using Gumbel-Softmax to approximate gradients for discrete text generation.

---

## 📂 Repository Structure
```text
📦 repository
┣ 📂 data/
┃ ┣ 📜 data.txt              # Full training dataset
┃ ┗ 📜 example_input.txt     # Sample conditions for inference testing
┣ 📂 weights/                # Saved model states (*.pth)
┣ 📜 dataset.py              # Custom DateDataset, DateTokenizer, and DataLoader
┣ 📜 models.py               # PyTorch implementations of the 5 architectures
┣ 📜 train.py                # Training loops, loss calculation, and GAN adversarial loop
┣ 📜 predict.py              # Inference script for date generation
┗ 📜 README.md               # Project documentation
```

---

## ⚙️ Setup & Installation
It is recommended to use a Conda environment to reproduce the results. The code is device-agnostic and can run on CPU, CUDA (NVIDIA GPUs), or MPS (Apple Silicon).

### 🧩 Prerequisites
- Python 3.10+
- Conda (recommended)
- PyTorch
- NumPy

### 📦 Create and Activate Environment
```bash
conda create -n date_gen python=3.10
conda activate date_gen
```

### 📥 Install Dependencies
```bash
pip install torch numpy
```

---

## 🚀 Usage

### 1. Training a Model
Train any of the five implemented models by specifying its name with the `--model` argument.

The training script automatically:
- Loads and tokenizes the dataset
- Splits data into training and validation sets
- Computes class weights for imbalance handling
- Saves the best model to the `weights/` directory based on validation loss

```bash
python train.py --model transformer
```

### Available Models
- `transformer`
- `seq2seq`
- `vae`
- `ae`
- `gan`

---

### 2. Inference / Prediction
Generate dates based on a file containing input conditions.

```bash
python predict.py -i data/example_input.txt -o data/predictions.txt --model seq2seq
```

### Arguments
- `-i`: Input file containing condition sequences
- `-o`: Output file where generated dates will be saved
- `--model`: Model to use for inference

The output file matches the assignment dataset format exactly.

```text
[WED] [JAN] [False] [180] 1-1-1800
[MON] [JAN] [False] [190] 6-1-1902
```

---

## 📊 Key Features
- Character-level date generation
- Conditional sequence modeling
- Five distinct deep generative architectures
- Automatic class imbalance handling
- Device-agnostic training (CPU, CUDA, MPS)
- Modular and extensible PyTorch codebase

---
