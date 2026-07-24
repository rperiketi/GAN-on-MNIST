# Generative Adversarial Network (GAN) on MNIST

Training a fully connected GAN (PyTorch) to generate handwritten digit
images, following the classic Generator vs. Discriminator minimax framework
of Goodfellow et al. (2014).

## Overview

A Generator and Discriminator are trained adversarially on the MNIST
dataset for 200 epochs. The Generator learns to map random noise vectors
into realistic 28×28 digit images; the Discriminator learns to tell real
MNIST digits apart from the Generator's fakes. The project tracks loss
curves over training and visualizes Generator output quality at epochs 1,
50, 100, 150, and 200.

## Dataset

- **Source:** MNIST handwritten digits, loaded via `torchvision.datasets.MNIST`
- **Training images:** 60,000, each 28×28 grayscale (784 pixels when flattened)
- **Batch size:** 128 → 468 batches/epoch
- **Normalization:** pixel values scaled from `[0, 1]` to `[-1, 1]` via `transforms.Normalize(mean=0.5, std=0.5)`, matching the Generator's `Tanh` output range

## Requirements

```bash
pip install torch torchvision numpy matplotlib
```

## Project Structure

```
.
├── GAN.ipynb        # Main notebook
├── gan_samples/      # Saved output (loss curve, per-epoch image grids) — generated on run
└── README.md
```

## How to Run

Open and run all cells in `GAN.ipynb` sequentially (Jupyter or Google
Colab; a GPU is recommended but not required — the notebook auto-detects
CUDA). It's organized as:

1. Imports
2. Hyperparameters & device setup
3. Dataset preparation (MNIST download + normalization)
4. Network definitions (Generator, Discriminator)
5. Model/optimizer initialization
6. Training loop (200 epochs, saves image grids at key epochs)
7. Loss curve plotting
8. Side-by-side comparison across epochs
9. Final loss value summary

Generated sample grids and the loss curve are saved to `gan_samples/`.

## Hyperparameters

| Parameter | Value |
|---|---|
| Latent (noise) dimension | 64 |
| Hidden layer size | 256 |
| Batch size | 128 |
| Epochs | 200 |
| Learning rate (both nets) | 0.0002 |
| Adam betas | (0.5, 0.999) |
| Loss function | Binary Cross-Entropy (BCE) |
| Real label (smoothed) | 0.9 |
| Fake label | 0.0 |

## Model Architecture

**Generator** (`64 → 784`)
- `Linear(64, 256)` → `LeakyReLU(0.2)`
- `Linear(256, 512)` → `LeakyReLU(0.2)`
- `Linear(512, 784)` → `Tanh`

LeakyReLU avoids the dying-neuron problem; `Tanh` keeps output pixels in
`[-1, 1]` to match the normalized training data.

**Discriminator** (`784 → 1`)
- `Linear(784, 512)` → `LeakyReLU(0.2)` → `Dropout(0.3)`
- `Linear(512, 256)` → `LeakyReLU(0.2)` → `Dropout(0.3)`
- `Linear(256, 1)` → `Sigmoid`

Dropout regularizes the Discriminator so it doesn't overpower the Generator
early in training.

## Training Procedure

Per mini-batch:

1. **Discriminator step:** compute BCE loss on real images (label 0.9,
   smoothed) and on Generator-produced fake images (label 0, Generator
   output detached so no gradient flows back), sum the two losses, and
   update the Discriminator.
2. **Generator step:** generate fresh fake images, pass through the
   Discriminator with target label 1 (fool the Discriminator), compute BCE
   loss, and update only the Generator.

## Results

### Loss Curve

| Epoch | Generator Loss | Discriminator Loss |
|---|---|---|
| 1 | 1.4145 | 0.9818 |
| 50 | 1.1313 | 1.2223 |
| 100 | 1.1162 | 1.2251 |
| 150 | 1.1124 | 1.2265 |
| 200 | 1.0988 | 1.2288 |

Training dynamics fall into three phases:

- **Phase 1 — Early instability (epochs 1–15):** Discriminator loss starts
  low (0.98) while Generator loss spikes to ~2.72 around epoch 5–8, as the
  Discriminator quickly learns to reject the Generator's initially noisy
  output.
- **Phase 2 — Convergence (epochs 15–50):** Generator loss drops from ~2.72
  to ~1.13; Discriminator loss rises from ~0.75 to ~1.22 as the two
  networks approach a competitive balance.
- **Phase 3 — Equilibrium (epochs 50–200):** Both losses plateau (Generator
  ~1.10–1.13, Discriminator ~1.22–1.23), consistent with a GAN nearing Nash
  equilibrium — the Discriminator can no longer reliably tell real from
  fake.

### Generator Output Quality Across Epochs

- **Epoch 1:** pure noise — blurry gray patches, no discernible digit structure.
- **Epoch 50:** dramatic jump in quality — recognizable digits (6, 1, 5, 8,
  9, 7, 2, 3) with sharp strokes, though some background noise remains.
- **Epoch 100:** further refinement — cleaner backgrounds, more stable digit shapes.
- **Epoch 150:** more uniform stroke thickness, darker/cleaner backgrounds,
  nearly converged with epoch 100's output.
- **Epoch 200:** clearest and most refined outputs — smooth, consistent
  strokes and clean backgrounds, showing a complete transformation from
  noise to convincing handwritten digits.

## Discussion

The three-phase loss behavior (early instability → rapid convergence →
stable equilibrium) matches the dynamics described in the original GAN
paper. Label smoothing (0.9 for real labels) and Dropout in the
Discriminator helped prevent the Discriminator from overpowering the
Generator early on — without these, the Phase 1 loss spike would likely be
more severe and recovery slower.

The fully connected architecture produced visually convincing MNIST digits
but doesn't exploit spatial structure in images. A convolutional GAN
(DCGAN) would likely produce sharper, more structured outputs by leveraging
local pixel correlations.

## Conclusion

The GAN successfully learned the MNIST data distribution, transforming
random noise into realistic handwritten digit images over 200 epochs of
training. Loss curves confirmed stable convergence after an initial
instability phase, and generated samples visibly improved from
structureless noise (epoch 1) to well-formed digits (epoch 50 onward).
Future improvements could include a convolutional (DCGAN) architecture,
pretrained embeddings, or Wasserstein loss for further training stability.

## Environment

- Python 3.x
- PyTorch / torchvision
- NumPy
- Matplotlib
