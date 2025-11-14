module.exports = {
  apps : [{
    name   : 'distributed_training_miner',
    script : 'neurons/miner.py',
    interpreter: '/workspace/DistributedTraining/venv/bin/torchrun',
    interpreter_args: '--nproc_per_node=' + '4',
    min_uptime: '5m',
    max_restarts: '5',
    env: {
      // Increase NCCL timeout to 30 minutes (1800 seconds) to prevent initialization timeouts
      NCCL_TIMEOUT: '1800',
      TORCH_NCCL_BLOCKING_WAIT: '1',
      // Set Gloo timeout to 1 hour (3600 seconds) to prevent Gloo operation timeouts
      GLOO_TIMEOUT_SECONDS: '3600'
    },
    args: ['--netuid','38','--subtensor.chain_endpoint','finney','--wallet.name','alexstev','--wallet.hotkey','newstart','--axon.port','21611','--dht.port','21634','--dht.ip','159.148.19.206']
  }]
}
