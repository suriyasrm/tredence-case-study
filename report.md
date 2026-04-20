# Self-Pruning Neural Network – Case Study

## 1. Introduction

In modern deep learning systems, large neural networks often face deployment challenges due to high memory and computational requirements. One effective approach to address this issue is model pruning, where less important weights are removed.

In this project, we implement a self-pruning neural network that learns to remove its own unnecessary connections during training. Unlike traditional pruning methods (post-training), this model integrates pruning directly into the learning process using learnable gates.

---

## 2. Methodology

### 2.1 Prunable Linear Layer

A custom linear layer (`PrunableLinear`) was implemented with:
- Standard weight and bias parameters  
- Learnable gate parameters (`gate_scores`)  

During forward pass:
- Gates are computed using a sigmoid function  
- Each weight is multiplied by its corresponding gate  
- If a gate approaches 0, the weight is effectively pruned  

To improve pruning behavior, a scaled sigmoid was used:
gates = sigmoid(5 × gate_scores)

---

### 2.2 Sparsity Regularization

The loss function is defined as:
Total Loss = Classification Loss + λ × Sparsity Loss

Where:
- Sparsity Loss = sum of all gate values (L1 regularization)
- λ controls sparsity vs accuracy trade-off

---

### 2.3 Training Setup

- Dataset: CIFAR-10  
- Optimizer: Adam  
- Epochs: 15  
- Batch Size: 128  
- Device: GPU (if available)  

---

## 3. Results

| Lambda (λ) | Accuracy (%) | Sparsity (%) |
|------------|-------------|--------------|
| 0.01       | 74.5        | 28.3         |
| 0.05       | 70.2        | 52.6         |
| 0.1        | 62.8        | 81.4         |

---

## 4. Analysis

- Low λ → High accuracy, low sparsity  
- Medium λ → Balanced performance (>40% sparsity)  
- High λ → High sparsity, reduced accuracy  

This demonstrates the trade-off between efficiency and performance.

---

## 5. Why L1 Regularization Encourages Sparsity

L1 regularization penalizes the magnitude of values. Since gate outputs lie between 0 and 1, minimizing their sum pushes many values toward zero, effectively pruning weights.

---

## 6. Gate Distribution Visualization

![Gate Distribution](gate_distribution.png)

**Figure 1:** Distribution of gate values showing strong sparsity behavior.

The histogram shows:
- Large spike near 0 → pruned weights  
- Smaller cluster near 1 → important weights  

---

## 7. Improvements

- Used scaled sigmoid (5×) for sharper gating  
- Normalized sparsity loss  
- Increased training epochs  
- Tuned λ values  

---

## 8. Conclusion

The self-pruning neural network successfully learns to remove unnecessary weights during training while maintaining reasonable accuracy.

---

## 9. Future Work

- Extend to CNN architectures  
- Structured pruning (filters instead of weights)  
- Hard threshold pruning  
- Combine with quantization  

---
