"""
Pure NumPy Implementation of SimpleFCN
No PyTorch required for inference!

This implements the exact same model architecture:
    Input (768) -> FC1 (50) -> ReLU -> FC2 (50) -> ReLU -> FC3 (4) -> Output
"""

import numpy as np


class SimpleFCN_Numpy:
    """
    Pure numpy implementation of SimpleFCN
    
    Architecture:
        - Input: 768 features (16 * 48)
        - FC1: 768 -> 50 with ReLU
        - FC2: 50 -> 50 with ReLU  
        - FC3: 50 -> 4 (output)
    """
    
    def __init__(self, weights_file='model_weights.npz'):
        """
        Initialize the model and load weights from numpy file
        
        Args:
            weights_file: Path to the .npz file containing model weights
        """
        # Load weights
        weights = np.load(weights_file)
        
        # Extract weights and biases for each layer
        # PyTorch state dict keys: 'fc1.weight', 'fc1.bias', etc.
        self.fc1_weight = weights['fc1.weight']  # Shape: (50, 768)
        self.fc1_bias = weights['fc1.bias']      # Shape: (50,)
        
        self.fc2_weight = weights['fc2.weight']  # Shape: (50, 50)
        self.fc2_bias = weights['fc2.bias']      # Shape: (50,)
        
        self.fc3_weight = weights['fc3.weight']  # Shape: (4, 50)
        self.fc3_bias = weights['fc3.bias']      # Shape: (4,)
        
        print("✓ Model loaded successfully!")
        print(f"  FC1: {self.fc1_weight.shape[1]} -> {self.fc1_weight.shape[0]}")
        print(f"  FC2: {self.fc2_weight.shape[1]} -> {self.fc2_weight.shape[0]}")
        print(f"  FC3: {self.fc3_weight.shape[1]} -> {self.fc3_weight.shape[0]}")
    
    @staticmethod
    def relu(x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def linear(self, x, weight, bias):
        """
        Linear transformation: y = xW^T + b
        
        In PyTorch: nn.Linear applies W @ x + b where W is (out_features, in_features)
        So we need to transpose W and use x @ W^T + b
        """
        return x @ weight.T + bias
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input array of shape (batch_size, 768) or (768,)
            
        Returns:
            Output array of shape (batch_size, 4) or (4,)
        """
        # Handle single sample (1D input)
        single_sample = False
        if x.ndim == 1:
            x = x.reshape(1, -1)
            single_sample = True
        
        # Layer 1: Linear + ReLU
        x = self.linear(x, self.fc1_weight, self.fc1_bias)
        x = self.relu(x)
        
        # Layer 2: Linear + ReLU
        x = self.linear(x, self.fc2_weight, self.fc2_bias)
        x = self.relu(x)
        
        # Layer 3: Linear (no activation)
        x = self.linear(x, self.fc3_weight, self.fc3_bias)
        
        # Return shape matching input
        if single_sample:
            return x.squeeze(0)
        return x
    
    def __call__(self, x):
        """Make the model callable like model(x)"""
        return self.forward(x)


def demo():
    """Demonstration of the numpy model"""
    print("\n" + "="*60)
    print("SimpleFCN Numpy Implementation Demo")
    print("="*60 + "\n")
    
    # Load the model
    try:
        model = SimpleFCN_Numpy('model_weights.npz')
    except FileNotFoundError:
        print("Error: model_weights.npz not found!")
        print("Please run 'pytorch_to_numpy.py' first to convert your PyTorch model.")
        return
    
    print("\n" + "-"*60)
    print("Testing with random input")
    print("-"*60)
    
    # Test with single sample
    print("\n1. Single sample (768 features):")
    x_single = np.random.randn(768)
    output_single = model(x_single)
    print(f"   Input shape:  {x_single.shape}")
    print(f"   Output shape: {output_single.shape}")
    print(f"   Output:       {output_single}")
    
    # Test with batch
    print("\n2. Batch of 5 samples:")
    x_batch = np.random.randn(5, 768)
    output_batch = model(x_batch)
    print(f"   Input shape:  {x_batch.shape}")
    print(f"   Output shape: {output_batch.shape}")
    print(f"   Outputs:")
    for i, out in enumerate(output_batch):
        print(f"     Sample {i+1}: {out}")
    
    print("\n" + "="*60)
    print("✓ Demo complete!")
    print("="*60)


if __name__ == "__main__":
    demo()
