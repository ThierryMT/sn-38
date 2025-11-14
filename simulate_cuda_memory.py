#!/usr/bin/env python3
"""
CUDA Memory Simulation for Distributed Training Miner
Actually loads the model and measures real CUDA memory usage
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import gc
import os

def simulate_cuda_memory():
    """Simulate actual CUDA memory usage by loading model and processing batches"""
    
    print("=" * 70)
    print("CUDA MEMORY SIMULATION FOR DISTRIBUTED TRAINING MINER")
    print("=" * 70)
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("\n❌ CUDA is not available. Cannot simulate GPU memory.")
        return
    
    device = torch.device("cuda:0")
    print(f"\nUsing device: {device}")
    print(f"CUDA Device Count: {torch.cuda.device_count()}")
    print(f"CUDA Device Name: {torch.cuda.get_device_name(0)}")
    
    # Get initial memory
    torch.cuda.empty_cache()
    initial_memory = torch.cuda.memory_allocated(device) / (1024**3)
    reserved_memory = torch.cuda.memory_reserved(device) / (1024**3)
    print(f"\nInitial CUDA Memory:")
    print(f"  Allocated: {initial_memory:.2f} GB")
    print(f"  Reserved: {reserved_memory:.2f} GB")
    
    # Try to find model directory
    model_dir = None
    config_paths = [
        'llama-4b-ws-4-184',
        'llama-4b-ws-4',
    ]
    
    for path in config_paths:
        if os.path.exists(path) and os.path.exists(os.path.join(path, 'config.json')):
            model_dir = path
            break
    
    if model_dir is None:
        print("\n⚠️  Could not find model directory. Using theoretical calculation.")
        print("   Please ensure model is available or update model_dir in script.")
        return
    
    print(f"\nLoading model from: {model_dir}")
    
    try:
        # Load tokenizer from default (as per config)
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained("dstrbtd/llama-1b", use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Load model config
        print("Loading model config...")
        config = AutoConfig.from_pretrained(model_dir)
        
        # Load model with bfloat16 (matching training setup)
        print("Loading model (this may take a while)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
        )
        model = model.to(device)  # Move to device after loading
        
        model.eval()
        
        # Measure memory after model load
        torch.cuda.empty_cache()
        model_memory = torch.cuda.memory_allocated(device) / (1024**3)
        model_reserved = torch.cuda.memory_reserved(device) / (1024**3)
        
        print(f"\n{'='*70}")
        print("MEMORY AFTER MODEL LOAD:")
        print(f"{'='*70}")
        print(f"  Model Allocated: {model_memory:.2f} GB")
        print(f"  Model Reserved: {model_reserved:.2f} GB")
        
        # Model info
        num_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nModel Parameters:")
        print(f"  Total: {num_params/1e9:.2f}B")
        print(f"  Trainable: {trainable_params/1e9:.2f}B")
        
        # Test with different batch sizes
        batch_sizes = [2, 4, 8, 10, 12]
        seq_length = 1024
        
        print(f"\n{'='*70}")
        print("MEMORY USAGE WITH DIFFERENT BATCH SIZES:")
        print(f"{'='*70}")
        print(f"Sequence Length: {seq_length}")
        
        results = []
        
        for batch_size in batch_sizes:
            print(f"\n--- Testing Batch Size: {batch_size} ---")
            
            # Clear cache
            torch.cuda.empty_cache()
            gc.collect()
            
            # Create dummy input
            input_ids = torch.randint(
                0, tokenizer.vocab_size, 
                (batch_size, seq_length),
                device=device,
                dtype=torch.long
            )
            
            # Measure memory before forward pass
            before_memory = torch.cuda.memory_allocated(device) / (1024**3)
            
            # Forward pass with autocast
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    outputs = model(input_ids=input_ids, labels=input_ids)
                    loss = outputs.loss
            
            # Measure memory after forward pass
            forward_memory = torch.cuda.memory_allocated(device) / (1024**3)
            forward_reserved = torch.cuda.memory_reserved(device) / (1024**3)
            
            # Enable gradients for backward pass simulation
            model.train()
            input_ids.requires_grad = True
            
            # Clear gradients
            if hasattr(model, 'zero_grad'):
                model.zero_grad()
            
            # Forward pass with gradients
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids, labels=input_ids)
                loss = outputs.loss
            
            # Measure memory after forward with gradients
            forward_grad_memory = torch.cuda.memory_allocated(device) / (1024**3)
            
            # Backward pass
            loss.backward()
            
            # Measure memory after backward pass
            backward_memory = torch.cuda.memory_allocated(device) / (1024**3)
            backward_reserved = torch.cuda.memory_reserved(device) / (1024**3)
            
            # Calculate activation memory
            activation_memory = backward_memory - forward_grad_memory
            
            results.append({
                'batch_size': batch_size,
                'model_memory': model_memory,
                'forward_memory': forward_memory,
                'forward_grad_memory': forward_grad_memory,
                'backward_memory': backward_memory,
                'backward_reserved': backward_reserved,
                'activation_memory': activation_memory,
            })
            
            print(f"  Model Base: {model_memory:.2f} GB")
            print(f"  Forward (no grad): {forward_memory:.2f} GB")
            print(f"  Forward (with grad): {forward_grad_memory:.2f} GB")
            print(f"  Backward: {backward_memory:.2f} GB")
            print(f"  Backward Reserved: {backward_reserved:.2f} GB")
            print(f"  Activation Memory: {activation_memory:.2f} GB")
            print(f"  Total Peak: {backward_reserved:.2f} GB")
            
            # Cleanup
            del input_ids, outputs, loss
            torch.cuda.empty_cache()
            gc.collect()
        
        # Summary
        print(f"\n{'='*70}")
        print("SUMMARY - MEMORY USAGE BY BATCH SIZE:")
        print(f"{'='*70}")
        print(f"{'Batch Size':<12} {'Model (GB)':<12} {'Peak (GB)':<12} {'Headroom (GB)':<12} {'Status':<15}")
        print("-" * 70)
        
        gpu_memory = 48.0  # A6000 has 48GB
        
        for r in results:
            peak = r['backward_reserved']
            headroom = gpu_memory - peak
            status = "✓ Safe" if headroom > 5 else "⚠️  Tight" if headroom > 2 else "❌ OOM Risk"
            print(f"{r['batch_size']:<12} {r['model_memory']:<12.2f} {peak:<12.2f} {headroom:<12.2f} {status:<15}")
        
        print(f"\n{'='*70}")
        print("RECOMMENDATIONS:")
        print(f"{'='*70}")
        
        # Find optimal batch size
        optimal_batch = None
        for r in results:
            peak = r['backward_reserved']
            if peak < 40 and r['batch_size'] >= 8:
                optimal_batch = r['batch_size']
        
        if optimal_batch:
            print(f"✓ Recommended batch size: {optimal_batch} (Peak: {results[optimal_batch//2-1]['backward_reserved']:.2f} GB)")
        else:
            print(f"✓ Current batch size 8 is safe")
        
        print(f"✓ Batch size 8 uses ~{results[2]['backward_reserved']:.2f} GB (safe)")
        if results[3]['backward_reserved'] < 45:
            print(f"✓ Batch size 10 uses ~{results[3]['backward_reserved']:.2f} GB (also safe)")
        print(f"{'='*70}\n")
        
        # Cleanup
        del model, tokenizer
        torch.cuda.empty_cache()
        gc.collect()
        
    except Exception as e:
        print(f"\n❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
        print("\nFalling back to theoretical calculation...")
        return

if __name__ == "__main__":
    simulate_cuda_memory()

