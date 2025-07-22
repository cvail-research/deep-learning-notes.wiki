# 3.1 Data Augmentation

The backbone of any deep‑learning system is **data plus architecture**. Abundant, diverse data lets a network discover robust patterns; without it, even the best model underfits.
When raw data are scarce, **data augmentation** steps in: synthetic transformations of existing samples that expose the model to new viewpoints, lighting conditions, and geometries, improving generalisation across supervised, self‑supervised, and reinforcement‑learning scenarios.

### Online vs Offline Augmentation

| Strategy                | Workflow                                                                  | Pros                                                                   | Cons                                                                                |
| ----------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| **Online (on‑the‑fly)** | Random transforms are applied in memory, per batch, during training.      | *Infinite* variety, no extra storage, easy to randomise probabilities. | Slight CPU/GPU overhead each iteration.                                             |
| **Offline (on‑disk)**   | Augmented images are pre‑generated and stored (e.g. ×5 the original set). | Zero runtime cost; deterministic runs; useful for slow I/O pipelines.  | Requires extra disk space; fixed once written; risk of label drift with some tasks. |

In practice, online augmentation dominates modern pipelines because it delivers a broader distribution for free and stays synchronised with labels.


### Canonical Augmentations for Images

| Augmentation                                      | What it does                                              | Why it helps                                                                               |
| ------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **Horizontal Flip**                               | Mirrors the image across the vertical axis.               | Makes the model invariant to left–right orientation (natural scenes, faces, street signs). |
| **Vertical Flip**                                 | Mirrors across the horizontal axis.                       | Useful in aerial, medical, and microscopic imagery where “up” has no semantic meaning.     |
| **Rotation**                                      | Rotates by a random angle (e.g. ±30 °).                   | Teaches rotational invariance; be sure to mask black borders in the loss term.             |
| **Random Crop / Resized Crop**                    | Extracts a random window and resizes back to target size. | Promotes object‑centred robustness; simulates zoom and translations.                       |
| **Color Jitter**                                  | Perturbs brightness, contrast, saturation, and hue.       | Forces the network to focus on shape and texture rather than absolute colour values.       |
| **Gaussian Blur**                                 | Convolves with a Gaussian kernel.                         | Models defocus or motion blur; improves resilience to real‑world camera shake.             |
| **Grayscale**                                     | Converts RGB to single‑channel intensity.                 | Encourages reliance on luminance patterns; handy when colour may vary widely.              |
| **Solarize / Posterize / Histogram Equalisation** | Non‑linear tone‑mapping operations.                       | Expands dynamic range; highlights edges and low‑contrast details.                          |

> **Task‑aware rule of thumb:**
> If colour carries semantic meaning (e.g. fine‑grained species recognition), avoid aggressive colour transforms. If geometry is rigid (e.g. printed digits), large rotations may break label integrity.


<div align="center">
<img width="500" height="500" alt="data_augments" src="https://github.com/user-attachments/assets/d93ad0c6-2ae4-4fde-9306-93b625e56b19" />
</div>

### Implementation Code

* **TorchVision**: `torchvision.transforms` ships battle‑tested building blocks—compose them with explicit probabilities for online pipelines.
  Docs: [https://pytorch.org/vision/main/transforms.html](https://pytorch.org/vision/main/transforms.html)
* **Albumentations**: a high‑performance, task‑agnostic library with GPU support and rich image‑specific transforms (elastic deformations, CLAHE, cutout, mixup, etc.).
  GitHub: [https://github.com/albumentations-team/albumentations](https://github.com/albumentations-team/albumentations)
* Custom Python / CUDA kernels: when latency is critical (real‑time inference) or exotic domain‑specific ops are needed.

Some final comments:

- Verify that synthetic pixels introduced by rotations or perspective warps are **ignored in the loss** (mask them or fill with realistic context).
- combine augmentations **probabilistically** rather than deterministically to avoid overfitting to a fixed pattern.
- Keep a **clean validation set**—never augment it—so metrics reflect true generalisation.


# 3.2 Batch Normalization

**Batch Normalization (BN)** is a critical innovation introduced to stabilize and accelerate the training of deep neural networks. Proposed by Sergey Ioffe and Christian Szegedy (2015), it normalizes intermediate activations within each mini-batch during training, ensuring stable gradients and facilitating faster convergence.

At a high level, BN performs two main operations:

1. **Normalization**: Computes the mean (μ) and variance (σ²) of each feature dimension across the batch, then normalizes each feature:

$$
\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}
$$

where $\epsilon$ is a small constant added for numerical stability.

2. **Scaling and Shifting**: Introduces learnable parameters $\gamma$ (scale) and $\beta$ (shift) to restore the representational power lost by normalization:

$$
y_i = \gamma \hat{x}_i + \beta
$$

These operations are applied independently to each feature channel, allowing the model to learn the optimal normalization for each dimension.

<div align="center">
  <!-- Espacio reservado para imagen del algoritmo de Batch Normalization -->
<img width="544" height="430" alt="1_jTPViestByum2ZZ3jXcmfw" src="https://github.com/user-attachments/assets/9e8c4643-12f1-4a28-b4ae-7e42d799dad6" />

</div>

### Benefits of Batch Normalization

* **Mitigates Internal Covariate Shift:** By reducing distributional changes in intermediate layers, BN stabilizes training dynamics.
* **Allows Higher Learning Rates:** BN's stabilizing effect permits larger learning rates, accelerating convergence.
* **Regularization Effect:** Slight stochasticity introduced by batch-level statistics provides mild regularization, potentially reducing overfitting.
* **Reduces Dependence on Initialization:** Networks become less sensitive to weight initialization, simplifying model training.

<div align="center">
  <!-- Espacio reservado para comparación visual con y sin Batch Normalization -->
<img width="535" height="363" alt="batch_norm_milestone" src="https://github.com/user-attachments/assets/ca667d2c-8d21-438d-8c68-1dbb98e87b81" />
</div>

### Practical Implementation

Batch Normalization layers are widely available in frameworks like:

* PyTorch: [`[torch.nn.BatchNorm2d](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)`](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)

Typically, BN is placed **after convolutional layers and before activation functions**.

```python
# PyTorch Example
import torch.nn as nn

layer = nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel_size=3),
    nn.BatchNorm2d(out_channels),
    nn.ReLU()
)
```

### Why Batch Normalization is Less Prevalent Today

Despite its popularity, recent architectures increasingly prefer alternatives like Layer Normalization, Group Normalization, and Instance Normalization, primarily due to:

* **Dependence on Batch Size:** BN performance degrades significantly with small batch sizes or inconsistent batch statistics (e.g., online learning or reinforcement learning scenarios).
* **Complexity in Distributed Training:** Calculating batch statistics across multiple GPUs adds complexity and can degrade computational efficiency.
* **Instability in Transfer Learning:** When fine-tuning pretrained models, different distributions can conflict with learned BN parameters, requiring recalibration or freezing of layers.

# 3.3 Dropout

Dropout, introduced by Geoffrey Hinton, Nitish Srivastava, Alex Krizhevsky, Ilya Sutskever (this guy is amazing), and Ruslan Salakhutdinov in 2014, is a powerful regularization technique designed to prevent overfitting in deep neural networks. It is conceptually simple yet highly effective, fundamentally altering the training dynamics and generalization capabilities of neural models.

### Core Concept

At each training step, Dropout randomly sets a fraction $p$ of input units to zero with probability $p$, effectively creating a thinned network structure for each iteration. Consequently, each neuron learns robust features rather than co-dependencies, diminishing overfitting and improving generalization. During inference, Dropout is disabled, and weights are scaled accordingly to preserve expected activations.

<div align="center">

<img width="500" height="150" alt="image" src="https://github.com/user-attachments/assets/cf220200-e7e7-407b-8708-360743ad989a" />

</div>

### Mathematical Perspective

Formally, Dropout can be expressed as:

$$
y_i^{(l)} = m_i^{(l)} \cdot x_i^{(l)}, \quad \text{where} \quad m_i^{(l)} \sim \text{Bernoulli}(1 - p)
$$

Here, $m_i^{(l)}$ is a binary mask sampled from a Bernoulli distribution. To maintain expected activations consistent during inference, the activations are typically scaled by $\frac{1}{1 - p}$.

### Dropout as Regularization and Ensemble

Dropout acts as implicit ensemble learning. Training with dropout can be interpreted as training exponentially many sub-networks that share parameters. At inference, averaging these sub-networks effectively simulates an ensemble, reducing variance and enhancing robustness.


### Implementation in PyTorch

PyTorch simplifies Dropout implementation with built-in modules such as `torch.nn.Dropout`. During training, neurons are randomly masked, and retained neurons are scaled by $\frac{1}{1-p}$ to maintain activation magnitudes consistent with inference time.

```python
import torch
import torch.nn as nn

# Example Dropout layer
layer = nn.Sequential(
    nn.Linear(in_features, out_features),
    nn.ReLU(),
    nn.Dropout(p=0.5)
)
```

Illustrating Dropout behavior with a random tensor:

<div align="center">
<img width="728" height="300" alt="image" src="https://github.com/user-attachments/assets/2c933b09-2271-4098-99fa-984824bfd05d" />

</div>

The retained neuron values precisely match explicit scaling by $\frac{1}{1 - p}$:

<div align="center">
<img width="728" height="300" alt="image" src="https://github.com/user-attachments/assets/f5287f80-4eba-44f2-b7c8-c879d28284a6" />

</div>

### Best Practices

* Typical values for dropout probability $p$ range between 0.2 to 0.5; excessively high values may degrade model capacity.
* Dropout should not be applied to the output layer.
* Some alternatives like Drop-path are more common today


# 3.4 Explicit Regularization (L2 vs Weight decay, L1)

# 3.5 LR scheduler

# 3.6 Optimizers

# 3.7 Logger (Wandb)