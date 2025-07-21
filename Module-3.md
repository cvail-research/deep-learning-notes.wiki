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



# 3.3 Dropout

# 3.4 Regularization

# 3.5 LR scheduler

# 3.6 Optimizadores

# 3.7 Logger (Wandb)