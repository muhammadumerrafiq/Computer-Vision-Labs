# CNN Visualization Lab — Results

**Student:** Muhammad Umer Rafiq | **Reg. No.:** FA23-BAI-013 | **COMSATS University Islamabad, Wah Campus**
**Environment:** Google Colab, Tesla T4 GPU (PyTorch) | **Input:** synthetic 256×256 grayscale building facade

---

## Part I — Filter Pipeline

**Kernels used (3×3):**

| # | Filter | Kernel |
|---|---|---|
| 1 | Horizontal Edge (Sobel) | `[[-1,-2,-1],[0,0,0],[1,2,1]]` |
| 2 | Vertical Edge (Sobel) | `[[-1,0,1],[-2,0,2],[-1,0,1]]` |
| 3 | Sharpen | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` |
| 4 | Gaussian Blur | `[[1,2,1],[2,4,2],[1,2,1]] / 16` |
| 5 | Emboss | `[[-2,-1,0],[-1,1,1],[0,1,2]]` |

**Tensor shapes:** A (conv) = 5×256×256, B (ReLU) = 5×256×256, C (MaxPool 2×2, s2) = 5×128×128, D (AvgPool 2×2, s2) = 5×128×128

### Input image
![input](results_images/input_image.png)

### 5 × 4 Feature-Map Grid (A: Raw Conv, B: ReLU, C: MaxPool, D: AvgPool)
![grid](results_images/feature_grid_5x4.png)

### Statistics table

| Filter | min(A) | max(A) | % pixels < 0 (A) | % zeros after ReLU (B) | mean MaxPool (C) | mean AvgPool (D) | peak MaxPool (C) | peak AvgPool (D) | Peak retention Avg/Max |
|---|---|---|---|---|---|---|---|---|---|
| Horizontal Edge | -3.706 | 3.688 | 50.247 | 50.247 | 0.187 | 0.090 | 3.688 | 1.843 | 0.500 |
| Vertical Edge | -3.000 | 3.739 | 54.893 | 54.893 | 0.186 | 0.089 | 3.739 | 1.883 | 0.504 |
| Sharpen | -1.117 | 2.776 | 6.696 | 6.696 | 0.641 | 0.539 | 2.776 | 1.848 | 0.666 |
| Gaussian Blur | 0.103 | 0.930 | 0.000 | 0.000 | 0.528 | 0.507 | 0.930 | 0.929 | 0.999 |
| Emboss | -2.298 | 4.607 | 7.811 | 7.811 | 0.769 | 0.571 | 4.607 | 3.210 | 0.697 |

### Q1 visual — ReLU vs Leaky ReLU (α=0.1) vs Sigmoid
![q1](results_images/q1_relu_alternatives.png)

Activation values at x = 0: ReLU = 0.0, Leaky ReLU = 0.0, Sigmoid = 0.5

### Q2 visual — dark ink on white background
![q2](results_images/q2_text_pooling.png)

Ink pixels surviving (value < 128): Original = **1822**, MaxPool (raw) = **285**, AvgPool (raw) = **542**

---

## Part II — Parameter Audit

Architecture: Input 32×32×3 → Conv1(5) → ReLU → Pool → Conv2(10) → ReLU → Pool → Global Avg Pool → Dense(10)

### Manual calculation

**Model A (3×3, Max Pooling)**
- Conv1: (3·3·3 + 1) × 5 = 28 × 5 = **140**
- Conv2: (3·3·5 + 1) × 10 = 46 × 10 = **460**
- Dense: (10 + 1) × 10 = **110**
- ReLU / Pooling / GAP = 0
- **Total = 710**

**Model B (5×5, Avg Pooling)**
- Conv1: (5·5·3 + 1) × 5 = 76 × 5 = **380**
- Conv2: (5·5·5 + 1) × 10 = 126 × 10 = **1260**
- Dense: (10 + 1) × 10 = **110**
- **Total = 1750**

### Audit table

| Model | Conv Architecture | Kernel | Pooling | Manual Count | Code Output |
|---|---|---|---|---|---|
| Model A (Standard) | Conv1: 5, Conv2: 10 | 3 × 3 | Max Pooling (2×2, s2) | **710** | **710** |
| Model B (Large Kernel) | Conv1: 5, Conv2: 10 | 5 × 5 | Avg Pooling (2×2, s2) | **1750** | **1750** |

Manual count equals framework count for both models (assert passed).

### Model B `torchinfo` summary
```
Layer (type:depth-idx)      Input Shape        Output Shape       Param #
Conv2d: 1-1                 [1, 3, 32, 32]     [1, 5, 32, 32]     380
ReLU: 1-2                   [1, 5, 32, 32]     [1, 5, 32, 32]     --
AvgPool2d: 1-3              [1, 5, 32, 32]     [1, 5, 16, 16]     --
Conv2d: 1-4                 [1, 5, 16, 16]     [1, 10, 16, 16]    1,260
ReLU: 1-5                   [1, 10, 16, 16]    [1, 10, 16, 16]    --
AvgPool2d: 1-6              [1, 10, 16, 16]    [1, 10, 8, 8]      --
AdaptiveAvgPool2d: 1-7      [1, 10, 8, 8]      [1, 10, 1, 1]      --
Flatten: 1-8                [1, 10, 1, 1]      [1, 10]            --
Linear: 1-9                 [1, 10]            [1, 10]            110
Total params: 1,750 | Trainable: 1,750 | Non-trainable: 0
```

---

## Part III — Evidence for Viva Questions

### Q3 — Parameter growth and receptive field
- Total: A = 710, B = 1750 → increase = (1750 − 710) / 710 = **146.48%**
- Conv-only: A = 600, B = 1640 → increase = **173.33%**
- Receptive field: 1 stacked 3×3 → 3×3; **2 stacked 3×3 → 5×5**

| Channels C→C | One 5×5 | Two 3×3 | Saved | % |
|---|---|---|---|---|
| 5 | 630 | 460 | 170 | 27.0% |
| 10 | 2510 | 1820 | 690 | 27.5% |
| 64 | 102,464 | 73,856 | 28,608 | 27.9% |

Specific to Model B: Conv1 5×5 = 380 vs 3×3→3×3 (3→5→5) = 370 (saved 10); Conv2 5×5 = 1260 vs (5→5→10) = 690 (saved 570).

### Q4 — Order of ReLU and MaxPool
- Patch `[[-2, 3], [-5, 1]]`: ReLU→MaxPool = **3.0**; MaxPool→ReLU = **3.0**
- All-negative patch: 0.0 vs 0.0
- Random tensor test (64×8×64×64 on GPU): identical = **True**
- ReLU operations per channel: before pooling = 4096, after pooling = 1024 (**4× fewer**)
- AvgPool does **not** commute: ReLU(AvgPool) = 0.0 vs AvgPool(ReLU) = 1.0

### Q5 — Filter collapse demo

| Initialisation | Final loss | Mean pairwise cosine similarity of filters |
|---|---|---|
| Identical | 0.693 | **1.000** (collapsed) |
| Kaiming (random) | 0.651 | **-0.152** (diverse) |
