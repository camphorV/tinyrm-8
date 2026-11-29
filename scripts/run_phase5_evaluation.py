"""Phase 5: run the full empirical evaluation and write the scorecard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_computer.config import (  # noqa: E402
    ADDER_EXPERIMENTS_JSON,
    SCORECARD_JSON,
    SCORECARD_MARKDOWN,
    TRAINING_LOGS_JSON,
)
from tiny_computer.evaluator import (  # noqa: E402
    assert_no_placeholders,
    available_model_names,
    run_full_evaluation,
    write_scorecard,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Restrict evaluation to these model names",
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate every available model and write the scorecard."""
    args = parse_args()
    names = args.models or available_model_names()
    print(f"Evaluating {len(names)} models: {', '.join(names)}")

    payload = run_full_evaluation(
        model_names=names,
        training_logs_path=TRAINING_LOGS_JSON,
        adder_experiments_path=ADDER_EXPERIMENTS_JSON,
    )
    assert_no_placeholders(payload)
    json_path, markdown_path = write_scorecard(payload)
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")

    for model_name, model_payload in payload["models"].items():
        per_step = model_payload["per_step"]
        print(
            f"  {model_name}: per-step exact "
            f"{per_step['exact_state_match_percent']:.2f}% "
            f"bitwise {per_step['bitwise_accuracy_percent']:.2f}%"
        )


if __name__ == "__main__":
    main()
