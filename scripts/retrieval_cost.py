"""Operation counts for the executed Pythia retrieval sweeps, including controls."""

from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
PARAMS = {128: 14067712, 256: 30494720, 512: 70426624}


def cost(queries, widths, steps):
    # 6 NeoX layers. QKV + output and both 4x MLP projections.
    dense = attention = 0
    for h in widths:
        for length, positions in steps:
            dense += 2 * (6 * 12 * h * h * length + 50304 * h * positions)
            attention += 4 * 6 * length**2 * h
    return dict(
        queries=queries,
        unique_parameters=sum(PARAMS[h] for h in set(widths)),
        updated_parameters=0,
        training_flops=0,
        model_calls_per_query=len(widths) * len(steps),
        dense_flops=dense * queries,
        attention_flops=attention * queries,
        total_matmul_flops=(dense + attention) * queries,
    )


def report():
    small = [128, 128, 256]
    shared = [(17, 1), (18, 2), (18, 2)]
    rollout = [(20, 1), (21, 2), (22, 3), (22, 3)]
    rank = [(22, 3)] * 3
    return {
        73: cost(1024, small, rollout),
        74: cost(1024, small + [512], shared),
        76: cost(1024, small, rollout),
        77: cost(1024, small, rank),
        79: cost(2048, small + [512], shared),
        81: cost(512, small, [(22, 3)]),
        82: cost(2048, small + [128], rank),
        84: cost(1152, small, rank),
    }


if __name__ == "__main__":
    for phase, data in report().items():
        dest = ROOT / "experiments" / str(phase) / "cost.json"
        if "--save" in sys.argv:
            dest.write_text(json.dumps(data, indent=2) + "\n")
        assert json.loads(dest.read_text()) == data
        print(phase, data["dense_flops"] / 1e12, data["total_matmul_flops"] / 1e12)
