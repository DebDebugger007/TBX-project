# Meeting prep: images to numbers, Decision Tree, SVM, MMD

Study notes. Each section ends with questions you should be able to answer
without looking.

---

## 1. How an X-ray becomes numbers

A computer stores a greyscale image as a grid of numbers. Each pixel is a
value from 0 (black) to 255 (white). After resizing, every X-ray is a
256 × 256 grid, which is **65,536 numbers**.

Why not feed all 65,536 pixels into the SVM?
- We have only 138 or 662 images. With far more numbers than images, the
  model memorises them (overfitting).
- A single pixel means almost nothing on its own. If the patient moves 2 cm,
  every pixel changes, but the disease doesn't.

So we **summarise** the image into a few numbers that describe it. This is
*feature extraction*. Our pipeline (`features.py`) computes 13:

| Group | How it's computed | Intuition |
|-------|-------------------|-----------|
| Intensity (6) | statistics of the 65,536 pixel values: mean, median, std, skewness, kurtosis, entropy | how bright, how much contrast, what shape the histogram has |
| Texture, GLCM (5) | reduce to 32 grey levels; count how often grey level *i* sits next to *j* (1 pixel apart, 4 directions); summarise the 32 × 32 count table | is the lung smooth or patchy? TB lesions make it patchy |
| Edges, Sobel (2) | Sobel filter = difference between neighbouring pixels (gradient); take its mean and std | how many sharp brightness changes there are |

**Small worked example of GLCM.** Take a 3 × 3 image with 2 grey levels:

```
0 0 1
0 1 1
1 1 1
```

Count horizontal neighbour pairs (left → right): (0,0) once, (0,1) twice,
(1,1) three times. Normalised, that's P(0,0)=1/6, P(0,1)=2/6, P(1,1)=3/6.
- *contrast* = Σ P(i,j)·(i−j)² = 2/6: neighbours differ a bit
- *homogeneity* is high when most of the weight is on i = j (neighbours alike)
- *energy* = Σ P² is high when a few pairs dominate (repetitive texture)

Result: each X-ray becomes **one row of 13 numbers** in `features.csv`, plus
its label (0 = normal, 1 = TB). Every model from here on only sees that table.

**Know:** why we don't use raw pixels; what GLCM counts; one feature from each
group and what it means physically.

---

## 2. Decision Tree

The tree asks yes/no questions about single features:

```
is glcm_contrast > 12.3 ?
├── yes → is edge_mean > 0.04 ? → yes: TB / no: Normal
└── no  → Normal
```

**How it picks a question.** It tries every feature and every threshold, and
keeps the split that makes the two groups *purest*. Purity is measured with
**Gini impurity**:

    Gini = 1 − p_normal² − p_TB²

- A group that is all one class has Gini = 0 (pure).
- A 50/50 group has Gini = 1 − 0.25 − 0.25 = 0.5 (worst case).

Example: 10 images (5 N, 5 TB), Gini 0.5. Split A gives (4N,1TB) and
(1N,4TB): each side has Gini 1 − 0.64 − 0.04 = 0.32, weighted average 0.32.
That's a good split, because impurity dropped from 0.5 to 0.32.

**Stopping it memorising:** `max_depth` (2–6 questions in a row) and
`min_samples_leaf` (1, 5 or 10 images per leaf), tuned by cross-validation.

**Strengths:** you can draw it and read off the rules (`tree_*.png`), and it
doesn't care about feature scale.
**Weaknesses:** unstable (a few changed images give a different tree); its
boundaries are only straight cuts along the axes.

**Know:** Gini by hand; what max_depth does; why the tree is a good choice for
interpretation.

---

## 3. Support Vector Machine (SVM)

Think of each image as a point in 13-dimensional space. The SVM draws the
boundary between Normal and TB that leaves the **widest gap (margin)** to the
nearest points of each class. Those nearest points are the *support vectors*:
only they decide where the boundary goes.

- **C** sets the trade-off between margin and errors. Small C allows some
  training mistakes for a wider, smoother margin. Large C tries to classify
  every training image correctly, which risks overfitting.
- **Kernel (RBF).** Real data is rarely separable by a straight line. The RBF
  kernel k(a,b) = exp(−γ‖a−b‖²) measures similarity between two images. This
  lets the boundary curve, like mapping the points into a higher-dimensional
  space where a straight cut works (the *kernel trick*).
- **γ (gamma)** sets how far each point's influence reaches. Large γ gives a
  very wiggly boundary (overfits); small γ gives a smooth one.
- **Scaling matters.** The SVM uses distances, so a feature measured in
  hundreds (mean brightness about 120) would swamp one in hundredths
  (edge_mean about 0.03). That's why `StandardScaler` comes first.

**Why the SVM beat the tree here:** it uses all 13 features at once with a
smooth boundary. The tree uses one feature per question, with hard cuts.

**Know:** what the margin and support vectors are; what C and γ do; why we scale.

---

## 4. How the models are evaluated

- **Stratified 5-fold CV, repeated 5 times**: 25 test scores, reported as
  mean ± std.
- **Nested tuning**: C, γ, max_depth are chosen *inside* each training part
  only. The test part is never used to choose settings.
- **AUC**: the chance that a random TB image gets a higher TB score than a
  random normal image (0.5 = guessing).
- **Sensitivity** matters most in screening, because a missed TB case is
  worse than a false alarm.

---

## 5. Domain shift and MMD (the RQ4 work)

**The problem.** Train on Shenzhen, test on Montgomery: the SVM finds 0 of 58
TB cases. The two hospitals used different machines, so the 13 numbers have
different distributions. The boundary learned in one hospital sits in the
wrong place for the other.

**MMD (Maximum Mean Discrepancy)** gives one number for how different two
sets of points are:

    MMD² = avg k(s,s') + avg k(t,t') − 2·avg k(s,t)

In words: (how similar Shenzhen images are to each other) + (how similar
Montgomery images are to each other) − 2 × (how similar they are to each
other *across* hospitals). If the two hospitals look alike, the cross term
equals the within terms and MMD² is about 0. With a Gaussian kernel it
compares the whole distribution, not only the averages. **Permutation test:**
shuffle the hospital labels 500 times. If a shuffled MMD is almost never as
big as the real one, the difference is real (p = 0.002).

**What we found** (`step5_domain_adaptation.py`):
- Hospital difference MMD² = 0.52, while the TB signal is 0.20 in Shenzhen
  and only 0.011 in Montgomery. The hospital difference is far bigger than
  the disease difference, so the model learns *which hospital*, not
  *which disease*.
- Three fixes, each going a step further, all using target images but
  **not** their labels:
  1. **Per-hospital standardisation**: match each feature's mean and std.
  2. **CORAL**: also match the correlations between features.
  3. **TCA** (Pan et al., 2011): find new features in which the MMD between
     hospitals is smallest. This is the MMD-based method.
- Montgomery → Shenzhen improves (tree 49% → 70%, SVM 73% → 77% with
  sensitivity 0.57 → 0.74). Shenzhen → Montgomery barely improves, because
  inside Montgomery the features hardly separate TB at all. Alignment can't
  create a signal that isn't there.

**Honest answer to "transfer without losing accuracy":** feature alignment
fixes the collapse and recovers part of the accuracy, but not all of it. The
root cause is that whole-image features describe the X-ray machine as well as
the lungs. Next options: compute features inside segmented lungs only, or
label a small number of target images (few-shot adaptation).

**The paper (Sachan et al., 2026, arXiv:2605.03787):** EfficientNetV2 plus a
Gaussian MMD loss between source and target features, on paediatric
pneumonia X-rays from two centres. Target accuracy 77.5% vs 72.0% for
standard MMD and 54.9% for Deep CORAL. Critique: preprint, single run, no
baseline without adaptation in the tables, pneumonia rather than TB.

**Know:** MMD formula in words; why the permutation test; the difference
between per-hospital scaling, CORAL and TCA; why Shenzhen → Montgomery stays
bad.

---

## Quick self-test

1. Why 13 features instead of 65,536 pixels?
2. Compute the Gini impurity of a leaf with 3 normal and 1 TB image. (0.375)
3. What happens to an SVM if you skip feature scaling?
4. What does a large γ do?
5. What does MMD² ≈ 0 mean? Why compare the hospital MMD with the
   normal-vs-TB MMD?
6. Why can't the target labels be used to choose TCA's settings?
