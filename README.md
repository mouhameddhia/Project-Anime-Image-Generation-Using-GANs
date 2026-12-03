# README: Anime Face Generation using DCGAN

This project implements a **Deep Convolutional Generative Adversarial Network (DCGAN)** in PyTorch to synthesize new, realistic anime character faces.

## Table of Contents
1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Network Architectures](#network-architectures)
4. [Hyperparameters](#hyperparameters)
5. [Training & Process Flow](#training--process-flow)
6. [Results & Analysis](#results--analysis)

---

## Overview
Generative Adversarial Networks (GANs) utilize two models competing in a zero-sum game setup:
- **Generator:** Learns to capture the dataset distribution and generate convincing fake images from a random noise space ($z$).
- **Discriminator:** Learns to estimate the probability that a sample came from the training data rather than the Generator.

This implementation follows the DCGAN architectural guidelines introduced by Radford et al., resulting in stable training on high-resolution image patterns.

## Dataset
- **Source:** `splcher/animefacedataset` hosted via Kaggle, containing high-quality crops of anime faces.
- **Preprocessing:** All images are resized to $64 \times 64$, converted to PyTorch Tensors, and normalized to range $[-1, 1]$ using standard mean and standard deviation parameters of $0.5$ across three RGB channels.

## Network Architectures
Both models rely on specialized deep convolutional structures:

### Generator
Maps a $100$-dimensional latent vector ($z \in \mathbb{R}^{100}$) up to a $3 \times 64 \times 64$ RGB image using a sequence of fractional-strided convolutions (`ConvTranspose2d`):
1. Input: $100 \times 1 \times 1 \rightarrow$ Hidden: $512 \times 4 \times 4$ 
2. Hidden: $512 \times 4 \times 4 \rightarrow$ Hidden: $256 \times 8 \times 8$
3. Hidden: $256 \times 8 \times 8 \rightarrow$ Hidden: $128 \times 16 \times 16$
4. Hidden: $128 \times 16 \times 16 \rightarrow$ Hidden: $64 \times 32 \times 32$
5. Hidden: $64 \times 32 \times 32 \rightarrow$ Output: $3 \times 64 \times 64$ (using `Tanh` activation function)

### Discriminator
Classifies whether an input image is real or generated using strided convolutions (`Conv2d`) and LeakyReLU activations (slope: $0.2$):
1. Input: $3 \times 64 \times 64 \rightarrow$ Hidden: $64 \times 32 \times 32$
2. Hidden: $64 \times 32 \times 32 \rightarrow$ Hidden: $128 \times 16 \times 16$
3. Hidden: $128 \times 16 \times 16 \rightarrow$ Hidden: $256 \times 8 \times 8$
4. Hidden: $256 \times 8 \times 8 \rightarrow$ Hidden: $512 \times 4 \times 4$
5. Hidden: $512 \times 4 \times 4 \rightarrow$ Output: $1$ (using no final activation, utilizing logits with `BCEWithLogitsLoss`)

## Hyperparameters
- **Epochs:** $50$
- **Batch Size:** $64$
- **Latent Dimension ($z$):** $100$
- **Learning Rate:** $1 \times 10^{-4}$
- **Optimizers:** Adam (for both Generator and Discriminator) with $\beta_1 = 0.5$ and $\beta_2 = 0.999$

## Training & Process Flow
1. **Initialize Weights:** Weights are initialized with a normal distribution ($
	ext{mean}=0, \text{std}=0.02$) as recommended in the DCGAN paper.
2. **Discriminator Step:** Minimizes loss on real labels (`1.0`) and fake generated labels (`0.0`).
3. **Generator Step:** Maximizes the Discriminator's error on generated images, guiding the generator to construct high-fidelity faces.

## Results & Analysis
- **Loss Curves:** Show typical GAN oscillations where both models adapt dynamically over thousands of training iterations.
- **Inference Generation:** Produces novel, unique character portraits from random vectors.
- **Latent Space Interpolation:** Seamless morphs from one face profile vector ($z_1$) to another ($z_2$), proving that the generator has successfully modeled a smooth, continuous manifold instead of merely memorizing images.