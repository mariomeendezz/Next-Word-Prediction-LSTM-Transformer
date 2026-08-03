# MNIST Generative Models

This repository explores two generative modeling approaches for synthesizing handwritten digits with PyTorch: a multilayer-perceptron generative adversarial network and a denoising diffusion probabilistic model. The complete workflow is implemented in [`mnist-generative-models.ipynb`](mnist-generative-models.ipynb), from dataset inspection and preprocessing to model training, sampling, and side-by-side comparison.

## Problem Overview

Generative modeling consists of learning the underlying distribution of a dataset so that new samples with similar characteristics can be produced. In this project, both models learn to generate grayscale handwritten digits while illustrating the differences between adversarial and diffusion-based training.

The project uses the [**MNIST dataset**](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html), which contains 70,000 grayscale images of handwritten digits with a resolution of `28x28` pixels. Its training split contains 60,000 examples, which are converted to tensors and normalized from `[0, 1]` to `[-1, 1]` for use by both models.

Dataset links:

- [MNIST dataset documentation](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST.html)
- [MNIST dataset website](https://yann.lecun.com/exdb/mnist/)

## Models Explored

The notebook evaluates an MLP-based GAN and a DDPM through their training behavior, generated samples, visual diversity, and inference cost.

### GAN Generator

The generator maps a 100-dimensional Gaussian latent vector through fully connected layers of 256, 512, and 1,024 units before producing a flattened 784-pixel image. LeakyReLU activations preserve gradients for negative inputs, while the final `tanh` bounds generated pixels to the same `[-1, 1]` range as the normalized dataset.

### GAN Discriminator

The discriminator receives a flattened image and progressively reduces its representation from 1,024 to 256 hidden units before returning a scalar probability. LeakyReLU activations and dropout help it distinguish real MNIST images from generated samples without relying too strongly on narrow visual cues.

### Adversarial Training

The GAN uses binary cross-entropy and separate Adam optimizers for the generator and discriminator. Each batch first updates the discriminator with real and detached synthetic images, then updates the generator using the discriminator's feedback. Once trained, the generator creates a complete batch of digits in a single forward pass.

### Denoising Diffusion Probabilistic Model

The DDPM uses a linear variance schedule with 1,000 timesteps and an MLP denoiser conditioned on sinusoidal timestep embeddings. Training minimizes mean squared error between injected and predicted Gaussian noise. Sampling starts from random noise and applies the learned reverse process sequentially from timestep 999 to 0.

## Evaluation

The models are evaluated qualitatively through generated image grids and training-loss curves. The notebook also compares visual quality, diversity, training stability, sampling speed, and the interpretation of each model's objective.

Sampling latency is measured with identical batch sizes. The GAN requires one generator pass, whereas the DDPM performs 1,000 sequential denoising evaluations, making diffusion inference substantially slower in this implementation.

Both models are trained for 25 epochs with fixed random seeds to improve reproducibility. The GAN uses binary cross-entropy and Adam, while the DDPM uses noise-prediction mean squared error, AdamW, and gradient clipping. The notebook concludes that the GAN provides the stronger speed-quality trade-off for this compact experiment, while the DDPM offers a more stable and directly interpretable training objective. Random seeds are fixed before model construction to improve reproducibility.

## Running the Notebook

Create and activate a virtual environment, then install the project dependencies.

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook cells sequentially because later experiments reuse the MNIST dataset, data loader, model classes, diffusion schedule, trained networks, sampling utilities, timing variables, and visualization results defined earlier. A CUDA-capable GPU is strongly recommended for DDPM training and sampling.

## License

The source code is available under the terms of the [MIT License](LICENCE.txt). The MNIST dataset is downloaded separately through `torchvision` and remains subject to the terms of its original source.
