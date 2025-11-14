# Incentive Mechanism of Distributed Training Subnet

## Overview

The subnet uses a **dual-component scoring system** that evaluates miners based on:
1. **Training Quality (75% weight)** - How well miners' gradients improve model performance
2. **AllReduce Participation (25% weight)** - Participation in distributed averaging rounds

The final score is multiplied by a **validity check** that ensures miners are uploading their work regularly.

---

## Final Score Formula

```
total.score = (normalized_train_score + normalized_all_reduce_score) × repo_valid_score
```

Where:
- `normalized_train_score = (0.75 × train.score) / train_scores_normalised`
- `normalized_all_reduce_score = (0.25 × all_reduce.score) / all_reduce_scores_normalised`
- `repo_valid_score = 1.0` if valid, `0.0` if invalid (acts as a multiplier)

**Key Point**: If `repo_valid_score = 0`, the entire score becomes 0 regardless of training quality.

---

## Component 1: Training Score (75% Weight)

### 1.1 Training Score Calculation

```
train.score = max(0, train.random.score × train.assigned.score)
```

The training score is the **product** of two sub-scores:

#### A. `train.random.score` (OpenSkill Rating)
- **What it measures**: Relative loss improvement on a **random unseen dataset**
- **How it's calculated**:
  1. Validator downloads miner's `gradients.pt` from R2
  2. Validator evaluates model loss **before** applying gradients
  3. Validator applies miner's gradients to the model
  4. Validator evaluates model loss **after** applying gradients
  5. Calculates **relative improvement**: `(loss_before - loss_after) / loss_before`
  6. Uses **OpenSkill rating system** to rank miners based on relative improvement
  7. Higher relative improvement → Higher OpenSkill rating → Higher `train.random.score`

**Formula for relative improvement**:
```python
relative = (loss_before - loss_after) / loss_before
# If loss_before = 3.0 and loss_after = 2.5:
# relative = (3.0 - 2.5) / 3.0 = 0.1667 (16.67% improvement)
# If loss_before = 3.0 and loss_after = 3.2:
# relative = (3.0 - 3.2) / 3.0 = -0.0667 (6.67% degradation - NEGATIVE!)
```

**Critical**: If `loss_after > loss_before`, the relative improvement is **negative**, which leads to a very low OpenSkill rating.

#### B. `train.assigned.score` (Generalization Check)
- **What it measures**: Whether gradients improve loss on **assigned data** more than on **random data**
- **Purpose**: Prevents overfitting to specific datasets
- **How it's calculated**:
  1. Validator evaluates loss improvement on miner's **assigned dataset** (same process as random)
  2. Compares: `assigned.absolute > random.absolute`
  3. Uses **exponential moving average** to smooth the binary result:
     ```python
     train.assigned.score = (1 - α) × old_score + α × (assigned.absolute > random.absolute)
     ```
  4. If assigned improvement > random improvement → score approaches 1.0
  5. If assigned improvement ≤ random improvement → score approaches 0.0

**Key Point**: This is a **binary check** that penalizes miners whose gradients only work well on their assigned data but not on random data.

### 1.2 OpenSkill Rating System

The OpenSkill system (https://arxiv.org/pdf/2401.05451) provides a probabilistic skill rating that:
- Accounts for uncertainty in performance
- Updates ratings based on relative performance between peers
- Uses the **PlackettLuce model** where higher gradient scores indicate better performance

**How it works**:
1. Each miner starts with a default OpenSkill rating (mu, sigma)
2. After each evaluation round, miners are ranked by `train.random.relative` (relative loss improvement)
3. OpenSkill updates each miner's rating based on their rank
4. `train.random.score = OpenSkill.ordinal()` (a single number representing skill)

**Important**: OpenSkill ratings are **relative** - your score depends on how you perform compared to other miners in the same round.

---

## Component 2: AllReduce Score (25% Weight)

### 2.1 AllReduce Score Calculation

```
all_reduce.score = 1.0 if SUCCESS or NON_PARTICIPATING, else 0.0
```

**Scoring Logic**:
- **SUCCESS**: Miner successfully participated in AllReduce averaging round → `score = 1.0`
- **NON_PARTICIPATING**: Miner was chosen but didn't participate (still gets `score = 1.0`)
- **FAIL**: Miner failed during AllReduce → `score = 0.0`
- **NOT_ALIVE**: Miner not chosen/alive → `score = 0.0`
- **WRONG_MODE**: Miner used wrong mode (CLIENT instead of SERVER) → `score = 0.0`

**Note**: There's a potential bandwidth bonus in the AllReduce calculation, but the final score is binary (1.0 or 0.0).

### 2.2 AllReduce Participation

AllReduce rounds occur periodically (every `blocks_per_allreduce` blocks) and involve:
- Miners synchronizing their model states
- Distributed averaging of gradients
- Network communication and coordination

**Key Point**: This is a **participation check** - you get full credit if you participate successfully, zero if you fail.

---

## Component 3: Repository Validity Check (Multiplier)

### 3.1 Validity Check

```
repo_valid_score = 1.0 if valid, else 0.0
```

**What makes a miner valid**:
1. R2 bucket exists: `{global_model_name}-{uid:03d}`
2. `gradients.pt` file exists in the expected location
3. File was uploaded within **MAX_UPLOAD_INTERVAL** (2400 seconds = 40 minutes)

**What makes a miner invalid**:
- R2 bucket doesn't exist
- `gradients.pt` file not found (404 error)
- File is older than 40 minutes
- Any exception during the check

**Critical**: This acts as a **multiplier** - if `repo_valid_score = 0`, the entire `total.score` becomes 0, regardless of training quality or AllReduce participation.

---

## Score Normalization

Both `train.score` and `all_reduce.score` are normalized using **L1 norm** before being combined:

```python
train_scores_normalised = ||train_scores||₁  # Sum of all train scores
all_reduce_scores_normalised = ||all_reduce_scores||₁  # Sum of all all_reduce scores

normalized_train_score = (0.75 × train.score) / train_scores_normalised
normalized_all_reduce_score = (0.25 × all_reduce.score) / all_reduce_scores_normalised
```

**Purpose**: Ensures the total weight across all miners sums to 1.0, making scores comparable across different validator rounds.

---

## Evaluation Flow

### Step 1: Repository Validity Check
- Validator checks if miner's R2 bucket and `gradients.pt` exist
- Updates `train.is_valid` flag
- Happens periodically (not every round)

### Step 2: Gradient Quality Evaluation (if miner is selected)
- Validator selects miners to evaluate (typically 25 miners per round)
- For each selected miner:
  1. Downloads `gradients.pt` from R2
  2. Evaluates loss on **random dataset** before/after applying gradients
  3. Calculates `train.random.relative` and `train.random.absolute`
  4. Evaluates loss on **assigned dataset** before/after applying gradients
  5. Calculates `train.assigned.relative` and `train.assigned.absolute`

### Step 3: OpenSkill Rating Update
- Validator ranks miners by `train.random.relative`
- Updates OpenSkill ratings for all evaluated miners
- Sets `train.random.score = OpenSkill.ordinal()`
- Updates `train.assigned.score` using moving average

### Step 4: Training Score Calculation
- Calculates `train.score = train.random.score × train.assigned.score`
- Ensures score is non-negative: `max(0, train.score)`

### Step 5: AllReduce Score Update
- Updates `all_reduce.score` based on latest AllReduce round results
- Binary: 1.0 for success, 0.0 for failure

### Step 6: Total Score Calculation
- Normalizes train and all_reduce scores
- Combines: `total.score = (normalized_train + normalized_all_reduce) × repo_valid`
- Validator uses `total.score` to set weights on-chain

---

## Key Insights for Miners

### 1. **Gradient Quality is Critical (75% weight)**
   - Your gradients must **reduce loss** on unseen data
   - If loss increases after applying your gradients, you get negative relative improvement
   - Negative relative improvement → Low OpenSkill rating → Low training score

### 2. **Generalization Matters**
   - Your gradients should work well on **both** assigned and random datasets
   - If gradients only work on assigned data, `train.assigned.score` approaches 0
   - This halves your training score even if OpenSkill rating is high

### 3. **Regular Uploads are Essential**
   - Upload `gradients.pt` at least every 40 minutes
   - If validator can't find your file, `repo_valid_score = 0` → entire score becomes 0
   - Upload failures or delays directly impact your rewards

### 4. **AllReduce Participation (25% weight)**
   - Participate successfully in AllReduce rounds
   - Failures result in `all_reduce.score = 0`, reducing your total score by 25%

### 5. **Relative Performance Matters**
   - OpenSkill ratings are relative to other miners
   - Even if your gradients improve loss, if others improve more, your rating may decrease
   - Focus on consistent, positive gradient quality

### 6. **Learning Rate Impact**
   - Too high learning rate → Loss increases after gradient application → Negative relative improvement
   - Too low learning rate → Minimal improvement → Low relative improvement
   - Optimal learning rate → Maximum positive relative improvement

---

## Example Calculation

**Scenario**: Miner UID 184

1. **Repository Check**: ✅ Valid (uploaded 10 minutes ago)
   - `repo_valid_score = 1.0`

2. **Gradient Evaluation**:
   - Random dataset: `loss_before = 3.0`, `loss_after = 2.5`
   - `train.random.relative = (3.0 - 2.5) / 3.0 = 0.1667`
   - Assigned dataset: `loss_before = 3.0`, `loss_after = 2.4`
   - `train.assigned.absolute = 0.6`, `train.random.absolute = 0.5`
   - `train.assigned.absolute > train.random.absolute` → ✅ True

3. **OpenSkill Rating**:
   - Ranked 5th out of 25 miners (based on relative improvement)
   - `train.random.score = 0.75` (OpenSkill ordinal)

4. **Assigned Score**:
   - `train.assigned.score = 0.9` (moving average of binary checks)

5. **Training Score**:
   - `train.score = 0.75 × 0.9 = 0.675`

6. **AllReduce Score**:
   - `all_reduce.score = 1.0` (successful participation)

7. **Normalization** (assuming sum of all train scores = 10.0, sum of all all_reduce scores = 20.0):
   - `normalized_train_score = (0.75 × 0.675) / 10.0 = 0.0506`
   - `normalized_all_reduce_score = (0.25 × 1.0) / 20.0 = 0.0125`

8. **Total Score**:
   - `total.score = (0.0506 + 0.0125) × 1.0 = 0.0631`

**Result**: Miner gets 6.31% of the total weight (before on-chain processing).

---

## Common Issues and Solutions

### Issue 1: Negative Gradient Quality
**Symptom**: `train.random.relative < 0` (loss increases after applying gradients)
**Cause**: Learning rate too high, unstable training, or incorrect gradient computation
**Solution**: Reduce learning rate, improve training stability, verify gradient computation

### Issue 2: Low OpenSkill Rating
**Symptom**: `train.random.score` is very low despite positive relative improvement
**Cause**: Other miners are performing better (relative ranking)
**Solution**: Improve gradient quality to rank higher, ensure consistent positive improvements

### Issue 3: Low Assigned Score
**Symptom**: `train.assigned.score` approaches 0
**Cause**: Gradients work on assigned data but not on random data (overfitting)
**Solution**: Improve generalization, reduce overfitting, ensure gradients work on diverse data

### Issue 4: Repository Invalid
**Symptom**: `repo_valid_score = 0`
**Cause**: Upload failures, R2 bucket issues, or files older than 40 minutes
**Solution**: Fix upload mechanism, ensure regular uploads, verify R2 credentials

### Issue 5: AllReduce Failures
**Symptom**: `all_reduce.score = 0`
**Cause**: Network issues, timeout, or wrong mode
**Solution**: Improve network stability, increase timeouts, verify AllReduce configuration

---

## Summary

The incentive mechanism rewards miners who:
1. ✅ Produce gradients that consistently **reduce loss** on unseen data
2. ✅ Generalize well (work on both assigned and random datasets)
3. ✅ Upload their work **regularly** (at least every 40 minutes)
4. ✅ Participate successfully in **AllReduce rounds**

The most critical factor is **gradient quality** (75% weight), which is measured by the relative loss improvement after applying gradients. Negative improvements (loss increases) result in very low scores, while positive improvements lead to higher OpenSkill ratings and better rewards.

