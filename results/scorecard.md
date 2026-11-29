# TinyRM-8 Empirical Scorecard

Adder results use unsigned integer addition modulo the word size as the reference. Register-machine results use the Python emulator.

## Table 1: Level 1 Logic Gates and Ripple-Carry Adder

### In-distribution (8-bit)

Operand pairs are sampled with replacement.

| Architecture | Bit accuracy (%) | Exact sum (%) | Max abs error |
| --- | --- | --- | --- |
| constructed_modular | 100.00 | 100.00 | 0.000000 |
| constructed_sequential | 100.00 | 100.00 | 0.000000 |
| trainable_modular | 67.71 | 6.29 | 0.771944 |
| trainable_sequential | 74.05 | 6.58 | 1.890766 |

### Out-of-distribution bit widths

| Bit width | Architecture | Bit accuracy (%) | Exact sum (%) |
| --- | --- | --- | --- |
| 12 | constructed_modular | 100.00 | 100.00 |
| 12 | constructed_sequential | 100.00 | 100.00 |
| 12 | trainable_modular | 61.66 | 0.45 |
| 12 | trainable_sequential | 50.03 | 0.00 |
| 16 | constructed_modular | 100.00 | 100.00 |
| 16 | constructed_sequential | 100.00 | 100.00 |
| 16 | trainable_modular | 58.51 | 0.00 |
| 16 | trainable_sequential | 50.56 | 0.05 |

### Gradient descent from random initialisation

Trained for 1500 epochs at learning rate 0.005 over 5 seeds.

| Initialisation | Mean best exact sum (%) | Max best exact sum (%) |
| --- | --- | --- |
| random | 3.16 | 6.54 |
| constructed | 100.00 | 100.00 |

## Table 2: Level 2 Register Machine Accuracy

| Model | Per-step exact (%) | Bitwise (%) | Rollout 1 (%) | Rollout 10 (%) | Rollout 50 (%) | Rollout 100 (%) | Rollout 500 (%) | Rollout 1000 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constructed_with_snap | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| constructed_no_snap | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_1step | 0.11 | 94.83 | 100.00 | 18.18 | 3.92 | 1.98 | 0.40 | 0.20 |
| trained_5step_bptt | 0.11 | 94.59 | 100.00 | 18.18 | 3.92 | 1.98 | 0.40 | 0.20 |
| trained_from_constructed | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_from_perturbed_0.01 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_from_perturbed_0.05 | 46.13 | 97.40 | 100.00 | 40.91 | 8.82 | 4.46 | 0.90 | 0.45 |
| trained_from_perturbed_0.10 | 0.00 | 86.53 | 50.00 | 9.09 | 1.96 | 0.99 | 0.20 | 0.10 |
| hybrid_frozen_alu | 0.24 | 92.57 | 100.00 | 18.18 | 3.92 | 1.98 | 0.40 | 0.20 |
| hybrid_frozen_control | 71.55 | 97.95 | 100.00 | 45.45 | 9.80 | 4.95 | 1.00 | 0.50 |

### Long Fibonacci rollout (1,005 steps)

| Model | Exact state match (%) | Max drift | Final R0 | Final R1 | Halted |
| --- | --- | --- | --- | --- | --- |
| constructed_with_snap | 100.00 | 0.000000 | 45 | 194 | True |
| constructed_no_snap | 100.00 | 0.000000 | 45 | 194 | True |
| trained_1step | 0.20 | 0.765052 | 126 | 1 | True |
| trained_5step_bptt | 0.20 | 0.773984 | 16 | 1 | False |
| trained_from_constructed | 100.00 | 0.000000 | 45 | 194 | True |
| trained_from_perturbed_0.01 | 100.00 | 0.071370 | 45 | 194 | True |
| trained_from_perturbed_0.05 | 0.50 | 0.573103 | 0 | 1 | False |
| trained_from_perturbed_0.10 | 0.10 | 1.575472 | 0 | 4 | False |
| hybrid_frozen_alu | 0.20 | 0.413945 | 0 | 0 | False |
| hybrid_frozen_control | 0.50 | 0.499759 | 0 | 0 | False |

## Table 3: Weight Noise Tolerance

| Model | sigma=1e-04 per-step (%) | sigma=1e-03 per-step (%) | sigma=5e-03 per-step (%) | sigma=1e-02 per-step (%) | sigma=5e-02 per-step (%) | sigma=1e-01 per-step (%) |
| --- | --- | --- | --- | --- | --- | --- |
| constructed_with_snap | 100.00 | 99.97 | 77.66 | 30.76 | 0.00 | 0.00 |
| constructed_no_snap | 100.00 | 100.00 | 97.17 | 63.75 | 0.00 | 0.00 |
| trained_1step | 0.11 | 0.11 | 0.11 | 0.11 | 0.00 | 0.00 |
| trained_5step_bptt | 0.11 | 0.11 | 0.11 | 0.11 | 0.00 | 0.00 |
| trained_from_constructed | 100.00 | 99.97 | 77.66 | 30.76 | 0.00 | 0.00 |
| trained_from_perturbed_0.01 | 100.00 | 100.00 | 95.35 | 59.76 | 0.00 | 0.00 |
| trained_from_perturbed_0.05 | 46.12 | 46.05 | 42.56 | 13.87 | 0.00 | 0.00 |
| trained_from_perturbed_0.10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| hybrid_frozen_alu | 0.24 | 0.24 | 0.18 | 0.12 | 0.00 | 0.00 |
| hybrid_frozen_control | 71.55 | 71.56 | 71.32 | 46.45 | 0.00 | 0.00 |

## Table 4: Basin Stability

| Regime | Initial accuracy (%) | Final accuracy (%) | Initial L2 distance | Final L2 distance |
| --- | --- | --- | --- | --- |
| trained_from_constructed | 100.00 | 100.00 | 0.0000 | 0.0000 |
| trained_from_perturbed_0.01 | 33.44 | 100.00 | 3.8396 | 3.9963 |
| trained_from_perturbed_0.05 | 0.00 | 46.15 | 19.1982 | 18.9936 |
| trained_from_perturbed_0.10 | 0.00 | 0.00 | 38.3965 | 38.2194 |

## Table 5: Parameter Count and Sparsity

| Model | Total parameters | Active parameters | Sparsity (%) |
| --- | --- | --- | --- |
| constructed_with_snap | 147429 | 2549 | 98.27 |
| constructed_no_snap | 118274 | 2039 | 98.28 |
| trained_1step | 147429 | 147404 | 0.02 |
| trained_5step_bptt | 147429 | 147401 | 0.02 |
| trained_from_constructed | 147429 | 2549 | 98.27 |
| trained_from_perturbed_0.01 | 147429 | 147317 | 0.08 |
| trained_from_perturbed_0.05 | 147429 | 147399 | 0.02 |
| trained_from_perturbed_0.10 | 147429 | 147415 | 0.01 |
| hybrid_frozen_alu | 147429 | 103615 | 29.72 |
| hybrid_frozen_control | 147429 | 17698 | 88.00 |

## Table 6: Sub-Vector, Opcode, and Carry-Chain Diagnostic Breakdown

A model can be highly bitwise accurate yet rarely exact. These columns localise where the remaining errors sit.

| Model | PC exact (%) | Registers exact (%) | HALT exact (%) | LOADI exact (%) | ADD exact (%) | JNZ exact (%) | HALT op exact (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| constructed_with_snap | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| constructed_no_snap | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_1step | 0.11 | 21.84 | 100.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| trained_5step_bptt | 0.11 | 20.51 | 100.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| trained_from_constructed | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_from_perturbed_0.01 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_from_perturbed_0.05 | 57.71 | 71.29 | 99.96 | 64.72 | 9.25 | 70.11 | 54.78 |
| trained_from_perturbed_0.10 | 0.00 | 0.26 | 64.09 | 0.00 | 0.00 | 0.00 | 0.00 |
| hybrid_frozen_alu | 4.88 | 9.57 | 64.09 | 0.69 | 0.00 | 0.60 | 0.00 |
| hybrid_frozen_control | 99.81 | 71.74 | 100.00 | 100.00 | 2.05 | 98.74 | 100.00 |

### ADD carry-chain bit-position accuracy

| Model | bit0 LSB (%) | bit3 (%) | bit7 MSB (%) | Destination register exact (%) |
| --- | --- | --- | --- | --- |
| constructed_with_snap | 100.00 | 100.00 | 100.00 | 100.00 |
| constructed_no_snap | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_1step | 75.95 | 73.84 | 63.90 | 22.09 |
| trained_5step_bptt | 67.05 | 61.87 | 63.73 | 13.76 |
| trained_from_constructed | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_from_perturbed_0.01 | 100.00 | 100.00 | 100.00 | 100.00 |
| trained_from_perturbed_0.05 | 61.27 | 68.03 | 66.74 | 16.67 |
| trained_from_perturbed_0.10 | 53.12 | 53.12 | 66.21 | 8.47 |
| hybrid_frozen_alu | 67.30 | 71.15 | 63.20 | 14.74 |
| hybrid_frozen_control | 51.96 | 54.06 | 62.29 | 1.05 |

## Table 7: Level 1 8-Bit Adder Width-Multiplier Sweep

Each full-adder cell has three hidden units at multiplier 1. The accuracy columns use the same sampled operand pairs as training.

Trained for 1500 epochs at learning rate 0.005 over 3 seeds.

| Hidden multiplier | Hidden units per cell | Total parameters | Mean best exact sum (%) | Max best exact sum (%) | Mean bit accuracy (%) |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 160 | 1.68 | 2.56 | 61.18 |
| 2 | 6 | 304 | 23.05 | 27.44 | 82.15 |
| 4 | 12 | 592 | 79.38 | 89.09 | 96.44 |
| 8 | 24 | 1168 | 100.00 | 100.00 | 100.00 |
