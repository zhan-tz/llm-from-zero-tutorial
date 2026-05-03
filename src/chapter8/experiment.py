"""
Experiment Management
====================

Tools for running and tracking experiments.
"""

import os
import json
import time
from typing import Dict, List, Any
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class Experiment:
    """Experiment configuration and results."""

    name: str
    config: Dict[str, Any]
    results: Dict[str, Any] = None
    timestamp: str = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

    def save(self, output_dir: str):
        """Save experiment to JSON file."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"{self.name}.json")

        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

        print(f"Experiment saved to {path}")

    @classmethod
    def load(cls, path: str):
        """Load experiment from JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)


def run_experiments(configs: List[Dict[str, Any]], output_dir: str = "experiments"):
    """
    Run multiple experiments with different configurations.

    Args:
        configs: List of experiment configurations
        output_dir: Directory to save results

    Returns:
        List of Experiment objects
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent))

    from chapter5.train import TrainerConfig, train
    from chapter3.model import GPT

    os.makedirs(output_dir, exist_ok=True)

    experiments = []

    for i, config_dict in enumerate(configs):
        print("\n" + "=" * 60)
        print(
            f"Running Experiment {i + 1}/{len(configs)}: {config_dict.get('name', f'exp_{i}')}"
        )
        print("=" * 60)

        # Create experiment
        exp = Experiment(name=config_dict.get("name", f"exp_{i}"), config=config_dict)

        try:
            # Create trainer config
            trainer_config = TrainerConfig(
                **{
                    k: v
                    for k, v in config_dict.items()
                    if k != "name" and k in TrainerConfig().__dict__
                }
            )

            # Train
            start_time = time.time()
            model = train(trainer_config)
            elapsed = time.time() - start_time

            # Record results
            exp.results = {
                "status": "completed",
                "training_time": elapsed,
                "final_loss": None,  # Would be populated from training
            }

        except Exception as e:
            print(f"❌ Experiment failed: {e}")
            exp.results = {"status": "failed", "error": str(e)}

        # Save experiment
        exp.save(output_dir)
        experiments.append(exp)

    return experiments


if __name__ == "__main__":
    # Example experiments
    print("Example: Running multiple experiments...")

    configs = [
        {
            "name": "small_lr",
            "batch_size": 4,
            "learning_rate": 1e-4,
            "max_steps": 50,
        },
        {
            "name": "large_lr",
            "batch_size": 4,
            "learning_rate": 1e-3,
            "max_steps": 50,
        },
    ]

    print("Note: This is a demonstration. Set max_steps higher for real experiments.")
    print("Experiment configs:")
    for config in configs:
        print(f"  - {config['name']}: lr={config['learning_rate']}")
