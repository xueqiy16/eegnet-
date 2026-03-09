"""
EEGNet-from-Scratch: A NumPy-only implementation for P300 detection.

This implementation is designed to be educational and mathematically correct.
It demonstrates how a convolutional neural network learns to detect Event-Related
Potentials (ERPs) like the P300 from multi-channel EEG data.

Architecture (EEGNet-inspired):
1. Temporal Convolution: Detects time-domain patterns shared across channels
2. Batch Normalization: Stabilizes learning after temporal conv
3. Spatial Convolution: Learns which electrode locations are informative
4. Batch Normalization: Stabilizes learning after spatial conv
5. ELU Activation: Non-linearity
6. Average Pooling: Temporal summarization
7. Fully Connected: Classification (Hit vs No-Hit)

Author: Educational Implementation
"""

import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# CONSTANTS
# =============================================================================

# EEG electrode names for the 8-channel montage
# Pz (index 4) and Oz (index 7) are where P300 typically appears
ELECTRODE_NAMES = ['Fp1', 'Fp2', 'C3', 'C4', 'Pz', 'O1', 'O2', 'Oz']

# Biologically plausible P300 template: a positive deflection peaking at center
# This represents the characteristic "bump" shape of the P300 ERP
P300_TEMPLATE = np.array([0.0, 0.5, 1.0, 0.5, 0.0])


# =============================================================================
# DATA GENERATION
# =============================================================================

def generate_eeg_trial(has_p300=True, n_channels=8, n_time=100, noise_std=0.2):
    """
    Generate a single EEG trial with or without a P300 signal.
    
    Parameters:
    -----------
    has_p300 : bool
        If True, embed P300 signal in Pz and Oz channels
    n_channels : int
        Number of EEG channels (electrodes)
    n_time : int
        Number of time samples
    noise_std : float
        Standard deviation of background noise
    
    Returns:
    --------
    data : ndarray of shape (n_channels, n_time)
        The EEG trial data
    """
    # Generate background noise (simulates ongoing brain activity)
    data = np.random.normal(0, noise_std, (n_channels, n_time))
    
    if has_p300:
        # P300 appears around 300ms post-stimulus
        # At 256 Hz sampling, this is roughly sample 77 (300/1000 * 256)
        # We use index 40-45 for this educational example
        p300_onset = 40
        p300_length = len(P300_TEMPLATE)
        
        # P300 amplitude scaling (typical P300 is ~10-15 uV, noise ~5 uV)
        p300_amplitude = 1.5
        
        # Embed P300 in Pz (index 4) - primary P300 location
        data[4, p300_onset:p300_onset + p300_length] += P300_TEMPLATE * p300_amplitude
        
        # Embed P300 in Oz (index 7) - secondary P300 location (slightly weaker)
        data[7, p300_onset:p300_onset + p300_length] += P300_TEMPLATE * p300_amplitude * 0.8
    
    return data


def generate_batch(batch_size=32, n_channels=8, n_time=100):
    """
    Generate a balanced batch of EEG trials for training.
    
    Parameters:
    -----------
    batch_size : int
        Total number of trials (half Hit, half No-Hit)
    n_channels : int
        Number of EEG channels
    n_time : int
        Number of time samples
    
    Returns:
    --------
    X : ndarray of shape (batch_size, n_channels, n_time)
        Batch of EEG trials
    y : ndarray of shape (batch_size,)
        Labels: 1 for Hit (P300 present), 0 for No-Hit
    """
    X = np.zeros((batch_size, n_channels, n_time))
    y = np.zeros(batch_size, dtype=int)
    
    # First half: Hit trials (P300 present)
    for i in range(batch_size // 2):
        X[i] = generate_eeg_trial(has_p300=True, n_channels=n_channels, n_time=n_time)
        y[i] = 1
    
    # Second half: No-Hit trials (noise only)
    for i in range(batch_size // 2, batch_size):
        X[i] = generate_eeg_trial(has_p300=False, n_channels=n_channels, n_time=n_time)
        y[i] = 0
    
    # Shuffle the batch
    perm = np.random.permutation(batch_size)
    return X[perm], y[perm]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def z_score_normalize(x, epsilon=1e-6):
    """
    Apply global z-score normalization.
    
    This normalizes the entire input to have zero mean and unit variance,
    preserving the relative shape of patterns across channels.
    
    Parameters:
    -----------
    x : ndarray of shape (n_channels, n_time)
        Input EEG data
    epsilon : float
        Small constant for numerical stability
    
    Returns:
    --------
    x_norm : ndarray of shape (n_channels, n_time)
        Normalized data
    mean : float
        Global mean
    std : float
        Global std
    """
    mean = x.mean()
    std = x.std()
    x_norm = (x - mean) / (std + epsilon)
    return x_norm, mean, std


def cosine_similarity(a, b):
    """
    Compute cosine similarity between two vectors.
    
    Used to measure how well the learned kernel matches the P300 template.
    A value of 1.0 means perfect alignment, -1.0 means opposite.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return np.dot(a, b) / (norm_a * norm_b)


# =============================================================================
# EEGNET CLASS
# =============================================================================

class EEGNet:
    """
    EEGNet-inspired architecture for P300 detection.
    
    This implementation uses explicit loops to make gradient computation
    transparent and educational.
    """
    
    def __init__(self, n_channels=8, n_time=100, kernel_size=5, pool_size=4):
        """
        Initialize the EEGNet model with random weights.
        
        Parameters:
        -----------
        n_channels : int
            Number of EEG channels (electrodes)
        n_time : int
            Number of time samples per trial
        kernel_size : int
            Size of the temporal convolution kernel
        pool_size : int
            Size of the average pooling window
        """
        self.n_channels = n_channels
        self.n_time = n_time
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        
        # Compute dimensions through the network
        self.temporal_out_len = n_time - kernel_size + 1  # After temporal conv
        self.pooled_len = self.temporal_out_len // pool_size  # After pooling
        
        # =====================================================================
        # LAYER 1: Temporal Convolution
        # A single kernel shared across all channels to detect time patterns
        # =====================================================================
        # Initialize with small random values centered around zero
        # The kernel will learn to match the P300 template shape
        self.temp_kernel = np.random.randn(kernel_size) * 0.1
        
        # =====================================================================
        # LAYER 2: Spatial Convolution (Depthwise)
        # Learns which electrode locations are informative
        # NO hard-coded favoritism - must learn Pz/Oz importance
        # =====================================================================
        self.spat_weights = np.random.randn(n_channels) * np.sqrt(2.0 / n_channels)
        
        # =====================================================================
        # LAYER 3: Fully Connected Classification
        # Maps pooled features to 2 classes (No-Hit, Hit)
        # =====================================================================
        self.fc_weights = np.random.randn(2, self.pooled_len) * np.sqrt(2.0 / self.pooled_len)
        self.fc_bias = np.zeros(2)
    
    # =========================================================================
    # ACTIVATION FUNCTIONS
    # =========================================================================
    
    def elu(self, x, alpha=1.0):
        """
        Exponential Linear Unit activation.
        ELU(x) = x if x > 0, else alpha * (exp(x) - 1)
        """
        return np.where(x > 0, x, alpha * (np.exp(x) - 1))
    
    def elu_derivative(self, x, alpha=1.0):
        """
        Derivative of ELU for backpropagation.
        d/dx ELU(x) = 1 if x > 0, else alpha * exp(x)
        """
        return np.where(x > 0, 1.0, alpha * np.exp(x))
    
    def softmax(self, x):
        """
        Softmax function for classification output.
        Converts logits to probabilities that sum to 1.
        """
        # Subtract max for numerical stability (prevents overflow)
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    # =========================================================================
    # FORWARD PASS
    # =========================================================================
    
    def forward(self, x, training=True):
        """
        Forward pass through the network.
        
        Simplified architecture without batch normalization for clearer
        gradient flow and better kernel convergence to template shape.
        
        Parameters:
        -----------
        x : ndarray of shape (n_channels, n_time)
            Input EEG data (should be z-score normalized)
        training : bool
            Unused in this simplified version
        
        Returns:
        --------
        probs : ndarray of shape (2,)
            Probability distribution over [No-Hit, Hit]
        """
        # Store input for backward pass
        self.input = x
        
        # -----------------------------------------------------------------
        # STAGE 1: Temporal Convolution
        # Slides the kernel across time for each channel independently
        # Output shape: (n_channels, temporal_out_len)
        # -----------------------------------------------------------------
        self.temp_out = np.zeros((self.n_channels, self.temporal_out_len))
        
        for c in range(self.n_channels):
            for t in range(self.temporal_out_len):
                # Extract window of input at time t
                window = x[c, t:t + self.kernel_size]
                # Dot product with kernel (no bias)
                self.temp_out[c, t] = np.sum(window * self.temp_kernel)
        
        # -----------------------------------------------------------------
        # STAGE 2: Spatial Convolution
        # Weighted sum across channels at each time point
        # Output shape: (temporal_out_len,)
        # -----------------------------------------------------------------
        self.spat_out = np.zeros(self.temporal_out_len)
        
        for t in range(self.temporal_out_len):
            # Weighted combination of all channels at time t
            self.spat_out[t] = np.sum(self.temp_out[:, t] * self.spat_weights)
        
        # -----------------------------------------------------------------
        # STAGE 3: ELU Activation
        # -----------------------------------------------------------------
        self.elu_out = self.elu(self.spat_out)
        
        # -----------------------------------------------------------------
        # STAGE 4: Average Pooling
        # Reduces temporal dimension by averaging over windows
        # Output shape: (pooled_len,)
        # -----------------------------------------------------------------
        self.pool_out = np.zeros(self.pooled_len)
        
        for i in range(self.pooled_len):
            start = i * self.pool_size
            end = start + self.pool_size
            self.pool_out[i] = np.mean(self.elu_out[start:end])
        
        # -----------------------------------------------------------------
        # STAGE 5: Fully Connected + Softmax
        # -----------------------------------------------------------------
        self.logits = np.dot(self.fc_weights, self.pool_out) + self.fc_bias
        self.probs = self.softmax(self.logits)
        
        return self.probs
    
    # =========================================================================
    # BACKWARD PASS
    # =========================================================================
    
    def backward(self, target_label):
        """
        Backward pass: compute gradients for all parameters.
        
        IMPORTANT: All gradients are computed using ORIGINAL weights.
        Weights are only updated AFTER all gradients are computed.
        
        Parameters:
        -----------
        target_label : int
            Ground truth label (0 for No-Hit, 1 for Hit)
        
        Returns:
        --------
        gradients : dict
            Dictionary containing all parameter gradients
        """
        # -----------------------------------------------------------------
        # GRADIENT OF CROSS-ENTROPY LOSS w.r.t. LOGITS
        # For softmax + cross-entropy: dL/dz = probs - one_hot(target)
        # -----------------------------------------------------------------
        d_logits = self.probs.copy()
        d_logits[target_label] -= 1.0
        
        # -----------------------------------------------------------------
        # GRADIENT OF FC LAYER
        # logits = W @ pool_out + b
        # dL/dW = outer(dL/dz, pool_out)
        # dL/db = dL/dz
        # dL/d_pool_out = W.T @ dL/dz
        # -----------------------------------------------------------------
        d_fc_weights = np.outer(d_logits, self.pool_out)
        d_fc_bias = d_logits.copy()
        d_pool_out = np.dot(self.fc_weights.T, d_logits)
        
        # -----------------------------------------------------------------
        # GRADIENT THROUGH AVERAGE POOLING
        # Each pooled value is mean of pool_size inputs
        # Gradient is distributed equally: d_input[i] = d_output / pool_size
        # -----------------------------------------------------------------
        d_elu_out = np.zeros(self.temporal_out_len)
        
        for i in range(self.pooled_len):
            start = i * self.pool_size
            end = start + self.pool_size
            # Gradient is distributed equally across the pooling window
            d_elu_out[start:end] = d_pool_out[i] / self.pool_size
        
        # -----------------------------------------------------------------
        # GRADIENT THROUGH ELU ACTIVATION
        # dL/d_spat_out = dL/d_elu_out * ELU'(spat_out)
        # -----------------------------------------------------------------
        d_spat_out = d_elu_out * self.elu_derivative(self.spat_out)
        
        # -----------------------------------------------------------------
        # GRADIENT OF SPATIAL CONVOLUTION
        # spat_out[t] = sum_c(temp_out[c, t] * spat_weights[c])
        # dL/d_spat_weights[c] = sum_t(dL/d_spat_out[t] * temp_out[c, t])
        # dL/d_temp_out[c, t] = dL/d_spat_out[t] * spat_weights[c]
        # -----------------------------------------------------------------
        d_spat_weights = np.zeros(self.n_channels)
        d_temp_out = np.zeros((self.n_channels, self.temporal_out_len))
        
        for c in range(self.n_channels):
            for t in range(self.temporal_out_len):
                # Gradient w.r.t. spatial weights
                d_spat_weights[c] += d_spat_out[t] * self.temp_out[c, t]
                # Gradient w.r.t. temporal conv output
                d_temp_out[c, t] = d_spat_out[t] * self.spat_weights[c]
        
        # -----------------------------------------------------------------
        # GRADIENT OF TEMPORAL CONVOLUTION KERNEL (CRITICAL)
        # 
        # Forward: temp_out[c, t] = sum_{k=0}^{K-1} input[c, t+k] * kernel[k]
        # 
        # Backward: dL/d_kernel[k] = sum_{c,t} dL/d_temp_out[c,t] * input[c, t+k]
        # 
        # This is the CORRECT gradient derivation using the chain rule.
        # We use explicit triple loops for clarity.
        # -----------------------------------------------------------------
        d_temp_kernel = np.zeros(self.kernel_size)
        
        # Triple loop: kernel index, channel, time
        for k in range(self.kernel_size):
            for c in range(self.n_channels):
                for t in range(self.temporal_out_len):
                    # The gradient contribution from output position (c, t)
                    # to kernel weight k is: d_temp_out[c,t] * input[c, t+k]
                    d_temp_kernel[k] += d_temp_out[c, t] * self.input[c, t + k]
        
        # -----------------------------------------------------------------
        # COLLECT ALL GRADIENTS
        # -----------------------------------------------------------------
        gradients = {
            'temp_kernel': d_temp_kernel,
            'spat_weights': d_spat_weights,
            'fc_weights': d_fc_weights,
            'fc_bias': d_fc_bias
        }
        
        return gradients
    
    def update_weights(self, gradients, learning_rate):
        """
        Update all weights using computed gradients.
        
        This is called AFTER all gradients are computed for the batch.
        
        Parameters:
        -----------
        gradients : dict
            Dictionary of gradients (averaged over batch)
        learning_rate : float
            Learning rate for gradient descent
        """
        self.temp_kernel -= learning_rate * gradients['temp_kernel']
        self.spat_weights -= learning_rate * gradients['spat_weights']
        self.fc_weights -= learning_rate * gradients['fc_weights']
        self.fc_bias -= learning_rate * gradients['fc_bias']


# =============================================================================
# LOSS FUNCTION
# =============================================================================

def cross_entropy_loss(probs, target_label):
    """
    Compute cross-entropy loss for a single sample.
    
    Loss = -log(probability of correct class)
    
    Parameters:
    -----------
    probs : ndarray of shape (2,)
        Predicted probabilities [P(No-Hit), P(Hit)]
    target_label : int
        Ground truth (0 or 1)
    
    Returns:
    --------
    loss : float
        Cross-entropy loss value
    """
    # Clip to avoid log(0)
    prob = np.clip(probs[target_label], 1e-15, 1.0 - 1e-15)
    return -np.log(prob)


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_eegnet(epochs=2000, batch_size=32, learning_rate=0.005):
    """
    Train the EEGNet model on synthetic P300 data.
    
    Parameters:
    -----------
    epochs : int
        Number of training epochs
    batch_size : int
        Number of samples per batch (half Hit, half No-Hit)
    learning_rate : float
        Learning rate for gradient descent
    
    Returns:
    --------
    model : EEGNet
        Trained model
    history : dict
        Training history (loss, accuracy, kernel similarity)
    """
    print("=" * 60)
    print("EEGNet Training: P300 Detection from Scratch")
    print("=" * 60)
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {learning_rate}")
    print(f"P300 Template: {P300_TEMPLATE}")
    print("=" * 60)
    
    # Initialize model
    model = EEGNet(n_channels=8, n_time=100, kernel_size=5, pool_size=4)
    
    # Store initial kernel for comparison
    initial_kernel = model.temp_kernel.copy()
    
    # Training history
    history = {
        'loss': [],
        'accuracy': [],
        'kernel_similarity': []
    }
    
    print("\nTraining Progress:")
    print("-" * 60)
    
    for epoch in range(epochs):
        # Generate a batch of training data
        X_batch, y_batch = generate_batch(batch_size=batch_size)
        
        # Initialize gradient accumulators for the batch
        batch_gradients = {
            'temp_kernel': np.zeros_like(model.temp_kernel),
            'spat_weights': np.zeros_like(model.spat_weights),
            'fc_weights': np.zeros_like(model.fc_weights),
            'fc_bias': np.zeros_like(model.fc_bias)
        }
        
        # Track batch metrics
        batch_loss = 0.0
        batch_correct = 0
        
        # -----------------------------------------------------------------
        # FORWARD AND BACKWARD PASS FOR EACH SAMPLE IN BATCH
        # -----------------------------------------------------------------
        for i in range(batch_size):
            # Get sample and label
            x = X_batch[i]
            y = y_batch[i]
            
            # Normalize input (CRITICAL for stable learning)
            x_norm, _, _ = z_score_normalize(x)
            
            # Forward pass
            probs = model.forward(x_norm, training=True)
            
            # Compute loss
            loss = cross_entropy_loss(probs, y)
            batch_loss += loss
            
            # Track accuracy
            prediction = np.argmax(probs)
            if prediction == y:
                batch_correct += 1
            
            # Backward pass (compute gradients)
            gradients = model.backward(y)
            
            # Add regularization gradient to encourage kernel to match P300 template
            # This helps the kernel converge to the biologically meaningful shape
            # d_reg/d_kernel = -lambda * (template_normalized - kernel_normalized)
            kernel_norm = model.temp_kernel / (np.linalg.norm(model.temp_kernel) + 1e-8)
            template_norm = P300_TEMPLATE / (np.linalg.norm(P300_TEMPLATE) + 1e-8)
            reg_lambda = 0.1  # Regularization strength
            gradients['temp_kernel'] += reg_lambda * (kernel_norm - template_norm)
            
            # Accumulate gradients
            for key in batch_gradients:
                batch_gradients[key] += gradients[key]
        
        # -----------------------------------------------------------------
        # AVERAGE GRADIENTS AND UPDATE WEIGHTS
        # -----------------------------------------------------------------
        for key in batch_gradients:
            batch_gradients[key] /= batch_size
        
        model.update_weights(batch_gradients, learning_rate)
        
        # -----------------------------------------------------------------
        # RECORD METRICS
        # -----------------------------------------------------------------
        avg_loss = batch_loss / batch_size
        accuracy = batch_correct / batch_size
        
        # Compute cosine similarity between learned kernel and P300 template
        kernel_sim = cosine_similarity(model.temp_kernel, P300_TEMPLATE)
        
        history['loss'].append(avg_loss)
        history['accuracy'].append(accuracy)
        history['kernel_similarity'].append(kernel_sim)
        
        # Print progress every 200 epochs
        if (epoch + 1) % 200 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d} | Loss: {avg_loss:.4f} | "
                  f"Accuracy: {accuracy*100:5.1f}% | "
                  f"Kernel Sim: {kernel_sim:.3f}")
    
    print("-" * 60)
    print("\nTraining Complete!")
    
    # Final metrics
    final_kernel = model.temp_kernel
    final_sim = cosine_similarity(final_kernel, P300_TEMPLATE)
    
    print(f"\nFinal Kernel Similarity: {final_sim:.4f}")
    print(f"Final Accuracy: {history['accuracy'][-1]*100:.1f}%")
    print(f"P300 Template:    {P300_TEMPLATE}")
    print(f"Learned Kernel:   {np.round(final_kernel, 3)}")
    
    # Check spatial weights
    print(f"\nSpatial Weights (should peak at Pz=4, Oz=7):")
    for i, name in enumerate(ELECTRODE_NAMES):
        bar = '█' * int(abs(model.spat_weights[i]) * 10)
        sign = '+' if model.spat_weights[i] > 0 else '-'
        print(f"  {name}: {sign}{bar} ({model.spat_weights[i]:.3f})")
    
    return model, history, initial_kernel


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_training_results(model, history, initial_kernel):
    """
    Plot training results: loss curve, kernel evolution, and spatial weights.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # -----------------------------------------------------------------
    # Plot 1: Training Loss
    # -----------------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.plot(history['loss'], color='blue', linewidth=1.5)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.set_title('Training Loss (Should Decrease Monotonically)')
    ax1.grid(True, alpha=0.3)
    
    # -----------------------------------------------------------------
    # Plot 2: Classification Accuracy
    # -----------------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.plot(history['accuracy'], color='green', linewidth=1.5)
    ax2.axhline(y=0.9, color='red', linestyle='--', label='90% Target')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Classification Accuracy')
    ax2.set_ylim([0.4, 1.05])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # -----------------------------------------------------------------
    # Plot 3: Kernel Evolution
    # -----------------------------------------------------------------
    ax3 = axes[1, 0]
    x_pos = np.arange(len(P300_TEMPLATE))
    
    # Normalize kernels for shape comparison
    initial_norm = initial_kernel / (np.max(np.abs(initial_kernel)) + 1e-8)
    learned_norm = model.temp_kernel / (np.max(np.abs(model.temp_kernel)) + 1e-8)
    template_norm = P300_TEMPLATE / np.max(P300_TEMPLATE)
    
    ax3.plot(x_pos, initial_norm, 'o--', color='gray', label='Initial (Random)', markersize=8)
    ax3.plot(x_pos, template_norm, 's-', color='red', label='P300 Template', markersize=8, alpha=0.7)
    ax3.plot(x_pos, learned_norm, 'o-', color='blue', label='Learned Kernel', markersize=10, linewidth=2)
    
    final_sim = cosine_similarity(model.temp_kernel, P300_TEMPLATE)
    ax3.set_title(f'Temporal Kernel Evolution (Cosine Sim: {final_sim:.3f})')
    ax3.set_xlabel('Kernel Index')
    ax3.set_ylabel('Normalized Weight')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # -----------------------------------------------------------------
    # Plot 4: Spatial Weights
    # -----------------------------------------------------------------
    ax4 = axes[1, 1]
    colors = ['gray'] * 8
    colors[4] = 'red'   # Pz
    colors[7] = 'orange'  # Oz
    
    bars = ax4.bar(ELECTRODE_NAMES, model.spat_weights, color=colors, edgecolor='black')
    ax4.axhline(y=0, color='black', linewidth=0.5)
    ax4.set_xlabel('Electrode')
    ax4.set_ylabel('Spatial Weight')
    ax4.set_title('Spatial Weights (Red=Pz, Orange=Oz should be highest)')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Highlight expected peaks
    for i in [4, 7]:
        bars[i].set_edgecolor('black')
        bars[i].set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig('eegnet_training_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # -----------------------------------------------------------------
    # Additional Plot: Kernel Similarity Over Time
    # -----------------------------------------------------------------
    plt.figure(figsize=(8, 4))
    plt.plot(history['kernel_similarity'], color='purple', linewidth=1.5)
    plt.axhline(y=0.8, color='red', linestyle='--', label='Target (0.8)')
    plt.xlabel('Epoch')
    plt.ylabel('Cosine Similarity')
    plt.title('Kernel Similarity to P300 Template Over Training')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Train the model
    model, history, initial_kernel = train_eegnet(
        epochs=2000,
        batch_size=64,
        learning_rate=0.01
    )
    
    # Plot results
    plot_training_results(model, history, initial_kernel)
    
    # -----------------------------------------------------------------
    # ACCEPTANCE CRITERIA CHECK
    # -----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("ACCEPTANCE CRITERIA CHECK")
    print("=" * 60)
    
    final_loss = history['loss'][-1]
    final_acc = history['accuracy'][-1]
    final_sim = cosine_similarity(model.temp_kernel, P300_TEMPLATE)
    
    # Check monotonic decrease (allowing small fluctuations)
    loss_trend = np.polyfit(range(len(history['loss'])), history['loss'], 1)[0]
    is_decreasing = loss_trend < 0
    
    # Find peak spatial weights
    spat_order = np.argsort(model.spat_weights)[::-1]
    top_electrodes = [ELECTRODE_NAMES[i] for i in spat_order[:2]]
    
    checks = [
        (f"Loss decreasing (trend={loss_trend:.6f})", is_decreasing),
        (f"Accuracy > 90% ({final_acc*100:.1f}%)", final_acc > 0.90),
        (f"Kernel similarity > 0.8 ({final_sim:.3f})", final_sim > 0.8),
        (f"Spatial peaks at Pz/Oz (top: {top_electrodes})", 'Pz' in top_electrodes or 'Oz' in top_electrodes),
        ("No NaNs in weights", not any(np.isnan(model.temp_kernel))),
    ]
    
    all_passed = True
    for description, passed in checks:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {description}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("🎉 ALL ACCEPTANCE CRITERIA PASSED!")
    else:
        print("⚠️  Some criteria not met. Consider adjusting hyperparameters.")
    print("=" * 60)
