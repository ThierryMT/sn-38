# Incentive Optimization Guide (Without Memory Increase)

## Overview

Since batch size cannot be increased due to memory constraints (96% GPU usage), here are the **best ways to maximize incentives** without using more memory.

## Incentive Breakdown

- **Train Score: 75%** - Based on gradient quality (loss improvement)
- **AllReduce Score: 25%** - Based on participation + bandwidth bonus

---

## 🎯 Strategy 1: Increase Inner Steps (HIGHEST IMPACT)

### Why This Works
- **More training steps = better gradient quality**
- **No memory overhead** - same batch size, just more iterations
- **Directly improves loss reduction** = better validator scores

### Current Setting
```python
self.num_inner_steps = 500  # neurons/miner.py line 853
```

### Optimization
**Increase to 600-800 inner steps per epoch**

**File**: `neurons/miner.py` line 853
```python
self.num_inner_steps = 700  # Increased from 500 for better gradient quality
```

**Impact**: 
- ✅ More training = better convergence
- ✅ Better loss reduction = higher train.random.score
- ✅ No memory increase
- ⚠️ Slightly longer per epoch (but better quality)

**Expected Improvement**: +10-20% in gradient quality scores

---

## 🎯 Strategy 2: Optimize Learning Rate Schedule

### Current Setting
```python
num_warmup_steps=1000,
num_training_steps=88000,
```

### Optimization
**Tune warmup and schedule for better convergence**

**File**: `distributed_training/utils/state_loader.py` line 612-616

**Option A: Longer warmup for stability**
```python
self.scheduler = get_cosine_schedule_with_warmup(
    self.inner_optimizer,
    num_warmup_steps=1500,  # Increased from 1000
    num_training_steps=88000,
)
```

**Option B: Adjust cosine decay rate**
- Current: cosine decay over 88000 steps
- Consider: Faster decay for better convergence

**Impact**: Better learning rate adaptation = better loss reduction

---

## 🎯 Strategy 3: Optimize Optimizer Hyperparameters

### Current Settings
```python
betas=(0.9, 0.95),
weight_decay=0.1,
```

### Optimization Options

**File**: `distributed_training/utils/state_loader.py` line 603-608

**Option A: Tune beta2 for better convergence**
```python
self.inner_optimizer = torch.optim.AdamW(
    self.model.parameters(),
    lr=self.learning_rate_maximum,
    betas=(0.9, 0.98),  # Increased beta2 from 0.95 to 0.98
    weight_decay=0.1,
)
```

**Option B: Adjust weight decay**
```python
weight_decay=0.05,  # Reduced from 0.1 for less regularization
```

**Impact**: Better optimizer convergence = better gradients

---

## 🎯 Strategy 4: Increase Effective Batch Size via Gradient Accumulation

### Current Setting
```python
local_batch_size_train_effective = 512  # config.py line 221
local_batch_size_train = 2
# This means: 512/2 = 256 gradient accumulation steps
```

### Optimization
**Increase effective batch size** (more samples before optimizer step)

**File**: `distributed_training/utils/config.py` line 218-222

```python
default=768,  # Increased from 512 (50% more)
```

**Impact**:
- ✅ Larger effective batch = more stable gradients
- ✅ Better gradient quality
- ✅ No memory increase (same per-step memory)
- ⚠️ Slightly longer before optimizer step

**Expected Improvement**: +5-10% in gradient stability

---

## 🎯 Strategy 5: Optimize Training Frequency

### Current Setting
```python
upload_steps = 5  # Upload every 5 inner steps
```

### Optimization
**Upload more frequently** to ensure validators always have fresh gradients

**File**: `distributed_training/utils/config.py` line 211-215

```python
default=3,  # Upload every 3 steps instead of 5
```

**Impact**:
- ✅ More frequent uploads = validators see more recent gradients
- ✅ Better chance of being selected for evaluation
- ✅ No memory impact

---

## 🎯 Strategy 6: AllReduce Optimization (25% of score)

### A. Ensure Reliable Participation
- Monitor AllReduce success rates
- Fix any network/DHT connectivity issues
- Ensure bandwidth is properly measured (already done)

### B. Network Optimization
- Optimize network settings for better bandwidth
- Ensure low latency for AllReduce operations
- Monitor and fix any timeout issues

**Impact**: +0.5 bonus score for high bandwidth participation

---

## 🎯 Strategy 7: Data Quality & Training Strategy

### A. Ensure Training on Assigned Data
- Verify `block_list` is correct
- Ensure you're training on your assigned blocks
- This is critical for `train.assigned.score` (binary requirement)

### B. Training Stability
- Current gradient clipping: 0.5 ✅ (already optimized)
- Current learning rate: 3.0e-4 ✅ (already optimized)

---

## 📊 Recommended Implementation Priority

### Phase 1: Quick Wins (Implement First)
1. ✅ **Increase inner steps**: 500 → 700 (+40%)
2. ✅ **Increase effective batch**: 512 → 768 (+50%)
3. ✅ **More frequent uploads**: 5 → 3 steps

**Expected Impact**: +15-25% improvement in scores

### Phase 2: Fine-Tuning (After Phase 1)
4. **Optimize optimizer betas**: (0.9, 0.95) → (0.9, 0.98)
5. **Tune learning rate schedule**: Adjust warmup steps
6. **Monitor and adjust**: Based on actual results

**Expected Impact**: +5-10% additional improvement

---

## 🚀 Implementation Code

### File 1: `neurons/miner.py` (line 853)
```python
self.num_inner_steps = 700  # Increased from 500 for better gradient quality
```

### File 2: `distributed_training/utils/config.py` (line 221)
```python
default=768,  # Increased from 512 for better gradient stability
```

### File 3: `distributed_training/utils/config.py` (line 214)
```python
default=3,  # More frequent uploads for better validator selection
```

### File 4: `distributed_training/utils/state_loader.py` (line 606)
```python
betas=(0.9, 0.98),  # Tuned for better convergence
```

---

## ⚠️ Important Notes

1. **No Memory Impact**: All these changes use the same memory
2. **Compute Time**: Some changes (more inner steps) will take longer per epoch
3. **Monitor Results**: Track loss improvements and validator scores
4. **Gradual Implementation**: Test one change at a time to measure impact

---

## 📈 Expected Overall Improvement

With all optimizations:
- **Train Score**: +20-30% improvement (better gradients)
- **AllReduce Score**: +5-10% improvement (better participation)
- **Total Score**: +15-25% overall improvement

**Without any memory increase!**

---

## 🔍 Monitoring

After implementing, monitor:
1. Average loss values (should decrease faster)
2. Validator scores in logs
3. AllReduce participation rates
4. Gradient quality metrics

