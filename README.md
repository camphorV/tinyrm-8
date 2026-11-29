# TinyRM-8: Neural Register Machine

TinyRM-8 implements an 8-bit, four-register machine in PyTorch. Hand-set affine weights and ReLU activations implement operand selection, ripple-carry addition, branching, and register writeback. A Python emulator provides reference states for unit tests, program rollouts, and the FastAPI visualizer.

## Results

| Experiment | Full-run result |
| --- | --- |
| Constructed ripple-carry adders | Exact on all 65,536 ordered pairs of 8-bit operands in the exhaustive test |
| Constructed register machine | 100% exact on 10,000 held-out transitions |
| Fibonacci rollout | 1,005 consecutive steps with exact reference states and zero activation drift |
| Constructed step network with bit snapping | 2,549 active parameters out of 147,429 (98.27% sparsity) |
| Randomly initialized 8-bit adder width sweep | Mean best exact-sum accuracy rose from 1.68% to 100.00% as hidden width increased from 3 to 24 units per full-adder cell |

The width sweep measures exact sums on the 4,096 sampled training pairs at the best recorded epoch for each of three seeds. In the register-machine ablation, training the control path with a frozen exact ALU reached 0.24% exact held-out transitions. Training the ALU with frozen exact control reached 71.55%.

[Full scorecard](results/scorecard.md) · [Raw metrics](results/scorecard.json) · [Methods and NVIDIA T4 reproduction](docs/experiments.md)

## Run the visualizer

Use Python 3.14. From the repository root, create and activate a virtual environment.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. On Windows and Linux, the CPU build is sufficient for the visualizer and tests.

```sh
python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
python -m uvicorn tiny_computer.app:app
```

Open <http://127.0.0.1:8000>. Select a preset, click **Reset**, and step through the program. The visualizer shows reference and neural register values, program counters, state activations, and per-step drift. Switch models or adjust activation and weight noise to inspect their effect on execution.

![TinyRM-8 visualizer at the end of the 1,005-step Fibonacci rollout, with matching registers and zero drift](docs/assets/visualizer.png)

Run the test suite with `python -m pytest`.

## Machine design

The 49-bit machine state contains a 16-position one-hot program counter, four 8-bit registers, and one halt flag. The 36-bit instruction vector contains a one-hot opcode, destination and source register selectors, an 8-bit immediate, and a one-hot branch target. The step network maps the combined 85-bit input to the next 49-bit state. The execution loop fetches instructions from an encoded 16-slot program ROM.

| Opcode | Effect |
| --- | --- |
| `LOADI rd, imm8` | Write the immediate to the destination register. |
| `ADD rd, rs` | Add the source register to the destination modulo 256. |
| `JNZ rd, addr` | Set the program counter to the target if the destination register is nonzero. |
| `HALT` | Set the halt flag and preserve the halted state on subsequent steps. |

Start with [constructed_machine.py](src/tiny_computer/constructed_machine.py) for the hand-set step network, [ripple_adder.py](src/tiny_computer/ripple_adder.py) for the arithmetic circuits, and [emulator.py](src/tiny_computer/emulator.py) for instruction semantics.
