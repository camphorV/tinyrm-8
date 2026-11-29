# Experiments

## Full-run artifacts

| Artifact | Contents |
| --- | --- |
| [Scorecard](../results/scorecard.md) and [raw metrics](../results/scorecard.json) | Adder results, ten register-machine variants, exact-state and bitwise accuracy, rollouts, weight noise, sparsity, and opcode diagnostics |
| [Adder experiments](../results/phase1_adder_experiments.json) | Logic-gate measurements, five-seed initialization comparison, and three-seed width sweep |
| [Training logs](../results/training_logs.json) | Per-epoch metrics for the eight trained register-machine variants |
| [Checkpoints](../results/checkpoints) | Two trained adders and eight trained register-machine variants used in the full run |

The bundled full run used CPU training on Windows with Python 3.14.3, PyTorch 2.15.0, and NumPy 2.5.4. The regenerated single-step checkpoint matched the archived per-epoch training history, held-out transition metrics, and Fibonacci rollout exactly.

## Measurement protocol

- The [exhaustive adder test](../tests/test_phase1_logic_and_adder.py) checks both constructed adders on all 256 × 256 ordered operand pairs. The scorecard's 8-bit adder row uses 65,536 sampled pairs. The 12- and 16-bit rows each use 2,000 sampled pairs. At those widths, the modular model transfers learned cell weights and the flat sequential model uses random initialization.
- The width sweep varies the number of hidden units in each full-adder cell across 3, 6, 12, and 24, corresponding to 160, 304, 592, and 1,168 total adder parameters. Each configuration runs for 1,500 epochs over three seeds at an initial learning rate of 0.005. Mean best exact-sum accuracy averages the best recorded accuracy per seed on the same 4,096 pairs used for training.
- Register-machine evaluation uses 10,000 held-out transitions and multiplication and Fibonacci rollouts. Per-transition exactness requires all 49 thresholded bits to agree with the emulator. Rollout exactness compares the decoded program counter, registers, and halt flag at each state. Activation drift measures the maximum distance from a raw activation to its nearest binary value. The scorecard also records maximum error against the actual reference bits. The 1,005-step Fibonacci program halts with R0 = 45 and R1 = 194 in the constructed model.
- Parameter sparsity is the fraction of step-network parameters with absolute value at most `1e-5`. Inference uses dense PyTorch layers.

## Reproduce the full run on an NVIDIA T4

Use Python 3.14 and an NVIDIA driver compatible with CUDA 13.2. Activate a fresh virtual environment and install the CUDA build of PyTorch.

```sh
python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132
python -m pip install -e ".[test]"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
```

The register-machine training script selects CUDA when available. The adder experiments and scorecard evaluation run on CPU. Set the output directory before launching the three scripts. The same variable directs the visualizer to a regenerated run.

| Shell | Output directory |
| --- | --- |
| Bash | `export TINYRM_RESULTS_DIR=runs/full` |
| PowerShell | `$env:TINYRM_RESULTS_DIR = 'runs/full'` |

```sh
python scripts/run_phase1_adder_experiments.py
python scripts/run_phase4_training.py
python scripts/run_phase5_evaluation.py
```

Run all three commands with their defaults to regenerate the scorecard, logs, and ten checkpoints in `runs/full/`. Register-machine training uses 80,000 single-step examples, 25,000 unrolled trajectories, 20 epochs, and a 1-, 3-, and 5-step BPTT curriculum. The scripts set seeds for data generation and initialization. Floating-point results can vary across devices and PyTorch builds.

[PyTorch wheel compatibility](https://github.com/pytorch/pytorch/blob/main/RELEASE.md#pytorch-cuda-support-matrix) · [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus)
