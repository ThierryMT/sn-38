#!/usr/bin/env python3
"""
Memory Usage Calculator for Distributed Training Miner
Calculates expected memory usage with current configuration
"""

import json
import os

def calculate_memory_usage():
    """Calculate memory usage for training with current settings"""
    
    # Model configuration (from config.json)
    try:
        with open('llama-4b-ws-4-184/config.json', 'r') as f:
            config = json.load(f)
        hidden_size = config.get('hidden_size', 2880)
        num_hidden_layers = config.get('num_hidden_layers', 30)
        vocab_size = config.get('vocab_size', 128256)
        intermediate_size = config.get('intermediate_size', 10080)
    except:
        # Fallback values
        hidden_size = 2880
        num_hidden_layers = 30
        vocab_size = 128256
        intermediate_size = 10080
    
    # Training configuration
    batch_size = 8  # Updated from 2 to 8
    seq_length = 1024
    world_size = 4  # 4 GPUs
    dtype_bytes = 2  # bfloat16 = 2 bytes
    
    # Estimated model parameters (4B model)
    # Approximate calculation for LLaMA architecture
    num_params = (
        vocab_size * hidden_size +  # Embedding
        num_hidden_layers * (
            4 * hidden_size * hidden_size +  # Attention QKV + output
            2 * hidden_size * intermediate_size +  # FFN
            hidden_size  # Layer norm params
        ) +
        hidden_size  # Final layer norm
    )
    
    print("=" * 70)
    print("MEMORY USAGE CALCULATION FOR DISTRIBUTED TRAINING MINER")
    print("=" * 70)
    print(f"\nModel Configuration:")
    print(f"  Hidden Size: {hidden_size}")
    print(f"  Number of Layers: {num_hidden_layers}")
    print(f"  Vocabulary Size: {vocab_size}")
    print(f"  Intermediate Size: {intermediate_size}")
    print(f"  Estimated Parameters: ~{num_params/1e9:.2f}B")
    
    print(f"\nTraining Configuration:")
    print(f"  Batch Size per GPU: {batch_size}")
    print(f"  Sequence Length: {seq_length}")
    print(f"  Number of GPUs: {world_size}")
    print(f"  Data Type: bfloat16 ({dtype_bytes} bytes)")
    
    # Memory calculations per GPU
    print(f"\n{'='*70}")
    print("MEMORY BREAKDOWN PER GPU (48GB A6000):")
    print(f"{'='*70}")
    
    # 1. Model Parameters (bfloat16)
    model_params_mb = (num_params * dtype_bytes) / (1024**2)
    model_params_gb = model_params_mb / 1024
    print(f"\n1. Model Parameters:")
    print(f"   {model_params_gb:.2f} GB ({num_params/1e9:.2f}B params × {dtype_bytes} bytes)")
    
    # 2. Optimizer States (AdamW: momentum + variance for each param)
    # Momentum: same size as params (bfloat16)
    # Variance: same size as params (bfloat16)
    optimizer_momentum_mb = (num_params * dtype_bytes) / (1024**2)
    optimizer_variance_mb = (num_params * dtype_bytes) / (1024**2)
    optimizer_total_gb = (optimizer_momentum_mb + optimizer_variance_mb) / 1024
    print(f"\n2. Optimizer States (AdamW):")
    print(f"   Momentum: {optimizer_momentum_mb/1024:.2f} GB")
    print(f"   Variance: {optimizer_variance_mb/1024:.2f} GB")
    print(f"   Total: {optimizer_total_gb:.2f} GB")
    
    # 3. Gradients (same size as parameters)
    gradients_gb = model_params_gb
    print(f"\n3. Gradients:")
    print(f"   {gradients_gb:.2f} GB")
    
    # 4. Activations (forward + backward)
    # Forward pass activations: batch_size * seq_len * hidden_size * num_layers
    # Each layer stores activations at multiple points
    activation_per_layer = batch_size * seq_length * hidden_size * dtype_bytes
    # Rough estimate: 3 activation points per layer (attention + FFN)
    activation_points_per_layer = 3
    forward_activations_mb = (activation_per_layer * num_hidden_layers * activation_points_per_layer) / (1024**2)
    # Backward pass roughly doubles activation memory
    backward_activations_mb = forward_activations_mb
    total_activations_gb = (forward_activations_mb + backward_activations_mb) / 1024
    print(f"\n4. Activations (Forward + Backward):")
    print(f"   Forward: {forward_activations_mb/1024:.2f} GB")
    print(f"   Backward: {backward_activations_mb/1024:.2f} GB")
    print(f"   Total: {total_activations_gb:.2f} GB")
    
    # 5. CUDA overhead and other buffers
    cuda_overhead_gb = 2.0  # Conservative estimate
    print(f"\n5. CUDA Overhead & Buffers:")
    print(f"   ~{cuda_overhead_gb:.2f} GB (estimated)")
    
    # Total memory per GPU
    total_memory_gb = (
        model_params_gb +
        optimizer_total_gb +
        gradients_gb +
        total_activations_gb +
        cuda_overhead_gb
    )
    
    print(f"\n{'='*70}")
    print(f"TOTAL MEMORY PER GPU: {total_memory_gb:.2f} GB")
    print(f"GPU MEMORY AVAILABLE: 48.00 GB")
    print(f"MEMORY HEADROOM: {48.00 - total_memory_gb:.2f} GB ({((48.00 - total_memory_gb)/48.00)*100:.1f}%)")
    print(f"{'='*70}")
    
    # Safety check
    if total_memory_gb > 45:
        print(f"\n⚠️  WARNING: Memory usage is high ({total_memory_gb:.2f} GB).")
        print(f"   Consider reducing batch size if you encounter OOM errors.")
    elif total_memory_gb > 40:
        print(f"\n✓ Memory usage is moderate ({total_memory_gb:.2f} GB).")
        print(f"   Good headroom available.")
    else:
        print(f"\n✓ Memory usage is safe ({total_memory_gb:.2f} GB).")
        print(f"   Plenty of headroom available.")
    
    # Total across all GPUs
    print(f"\n{'='*70}")
    print(f"TOTAL MEMORY ACROSS ALL GPUs: {total_memory_gb * world_size:.2f} GB")
    print(f"TOTAL GPU MEMORY AVAILABLE: {48 * world_size:.2f} GB")
    print(f"{'='*70}")
    
    # Recommendations
    print(f"\n{'='*70}")
    print("RECOMMENDATIONS:")
    print(f"{'='*70}")
    if total_memory_gb < 35:
        print("✓ You can safely increase batch size to 10-12 for even better gradient quality")
    elif total_memory_gb < 40:
        print("✓ Current batch size (8) is optimal")
    else:
        print("⚠ Consider keeping batch size at 8 or reducing to 6 if OOM occurs")
    
    print(f"\n✓ Batch size increased from 2 to 8 (4x increase)")
    print(f"  This will significantly improve gradient quality and training stability")
    print(f"✓ Learning rate increased from 2.5e-4 to 3.0e-4 for faster convergence")
    print(f"✓ Gradient clipping reduced from 1.0 to 0.5 for better stability")
    print(f"✓ Bandwidth measurement now uses actual speedtest instead of random values")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    calculate_memory_usage()

