# Miner Restart Commands

## ✅ Miner Successfully Restarted!

The miner has been restarted with all optimizations applied.

## Commands Used

```bash
# Restart the miner to apply all updates
pm2 restart distributed_training_miner

# Check status
pm2 status

# View logs
pm2 logs distributed_training_miner

# View last 50 lines
pm2 logs distributed_training_miner --lines 50 --nostream
```

## What Was Applied

All the following optimizations are now active:

1. ✅ **Inner Steps**: 500 → 700 (+40%)
2. ✅ **Effective Batch Size**: 512 → 768 (+50%)
3. ✅ **Upload Frequency**: Every 5 → Every 3 steps
4. ✅ **Learning Rate**: 2.5e-4 → 3.0e-4
5. ✅ **Gradient Clipping**: 1.0 → 0.5
6. ✅ **Optimizer Beta**: (0.9, 0.95) → (0.9, 0.98)
7. ✅ **Warmup Steps**: 1000 → 1500
8. ✅ **Bandwidth Measurement**: Real speedtest

## Monitoring

After restart, you should see:
- Inner steps counting up to 700 (instead of 500)
- More frequent uploads (every 3 steps)
- Better loss reduction over time
- Improved gradient quality

## Useful Commands

```bash
# Watch logs in real-time
pm2 logs distributed_training_miner --lines 100

# Check GPU memory usage
watch -n 1 nvidia-smi

# Check process status
pm2 list

# Restart if needed
pm2 restart distributed_training_miner

# Stop miner
pm2 stop distributed_training_miner

# Start miner
pm2 start distributed_training_miner
```

## Expected Behavior

- **Training will take longer per epoch** (more inner steps: 700 vs 500)
- **But gradient quality will be significantly better**
- **Loss should decrease faster** (higher learning rate + better optimizer)
- **More stable training** (tighter gradient clipping)

## Troubleshooting

If you see any errors after restart:
1. Check logs: `pm2 logs distributed_training_miner --lines 100`
2. Verify GPU memory: `nvidia-smi`
3. Check if process is running: `pm2 status`
4. If issues persist, you can revert changes individually

