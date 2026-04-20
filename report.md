# Self-Pruning Neural Network

##  Overview

This project implements a **self-pruning neural network** that dynamically removes unnecessary connections during training. Instead of pruning weights after training, the model learns which connections are less important and suppresses them using learnable gating parameters.

The objective is to achieve an optimal balance between **model accuracy** and **network sparsity**, resulting in a more efficient and compact model.

---

##  Approach

### 1. Prunable Linear Layer

A custom `PrunableLinear` layer was implemented where each weight is associated with a learnable gate parameter.

The effective weight is defined as:

\[
W_{\text{effective}} = W \times \sigma(G)
\]

Where:
- \( W \): original weights  
- \( G \): learnable gate scores  
- \( \sigma \): sigmoid function  

If a gate approaches zero, the corresponding weight is effectively pruned from the network.

---

### 2. Sparsity-Inducing Loss

To encourage pruning, an L1 penalty is applied on the gate values:

\[
\text{Total Loss} = \text{CrossEntropyLoss} + \lambda \cdot \sum |\sigma(G)|
\]

#### Why L1 Regularization Encourages Sparsity

- L1 penalizes non-zero values directly  
- It pushes many gate values toward zero  
- This leads to a sparse network with fewer active connections  

---

### 3. Training Strategy

A key improvement was the introduction of a **warm-up phase**:

- Initial epochs: train using only classification loss  
- Later epochs: introduce sparsity regularization  

This prevents premature pruning and allows the network to first learn meaningful representations before removing connections.

---

##  Results

| Lambda | Test Accuracy (%) | Sparsity (%) |
|--------|------------------|-------------|
| 1e-05  | 58.98            | 9.57        |
| 5e-05  | 58.00            | 38.11       |
| 0.0001 | 58.11            | 53.17       |

---

##  Observations

### 1. Accuracy–Sparsity Trade-off

- Increasing λ increases sparsity  
- Accuracy remains relatively stable (~58%) even at higher sparsity levels  
- This indicates that many connections are redundant  

---

### 2. Effective Pruning

A key observation is that the model achieves over **50% sparsity while maintaining nearly the same accuracy (~58%)**.  

This demonstrates that:
- A large number of network connections are not critical  
- The model successfully identifies and removes less important weights  

---

### 3. Stable Training

- The warm-up strategy significantly improved training stability  
- Prevented early collapse caused by aggressive pruning  
- Enabled gradual and controlled sparsification  

---

##  Gate Distribution Analysis

The histogram of gate values shows:

- A strong concentration near **0**, indicating pruned connections  
- A smooth distribution across intermediate values  
- A smaller set of higher values representing important connections  

This confirms that the model performs **selective pruning**, rather than uniformly suppressing all weights.

---

##  Conclusion

This project demonstrates that neural networks can **learn to prune themselves during training** using differentiable gating mechanisms.

Key takeaways:
- L1 regularization on gates effectively induces sparsity  
- Warm-up training is crucial for stable pruning  
- Significant sparsity (~53%) can be achieved without major accuracy loss  

The final model achieves a strong balance between **efficiency and performance**, making it suitable for deployment in resource-constrained environments.

---

## Future Improvements

- Explore alternative gating methods (e.g., hard concrete gates)  
- Extend pruning to convolutional layers  
- Measure inference speed improvements  
- Experiment with larger architectures or datasets  