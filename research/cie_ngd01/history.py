"""External developmental-memory controls on the same frozen phase consumer."""
import time

import numpy as np
import torch

from geometry import ridge
from intervention import features
from model import cells, configure, examples
from periodic import score
from repair import RepairedPhase
from run import ART, save_json


def coefficients(x, labels):
    return np.stack((ridge(x[:, :32], labels[:, 0]), ridge(x[:, 32:], labels[:, 1])))


@torch.no_grad()
def run():
    wall, cpu = time.perf_counter(), time.process_time()
    real = np.load(ART / "step125_coordinate_coefficients.npy")
    candidate = RepairedPhase("probe_prototype", real)
    candidate.restore(ART / "step125_probe_prototype.pt")
    old = np.load(ART / "update025_control_outputs.npz")
    n = 168
    old_tokens = torch.from_numpy(old["168_0_fit_tokens"][:n])
    old_labels = old["168_0_fit_coordinates"][:n]
    x, _, _ = features(candidate.base.model, old_tokens)
    lookup = {"genuine": real, "association_free": np.column_stack(
        (np.zeros((2, 32)), old_labels.mean(0)))}
    rng = np.random.default_rng(12501)
    states = cells("train")
    for i in range(8):
        lookup[f"joint_shuffle_{i}"] = coefficients(x, old_labels[rng.permutation(n)])
        marginal = np.column_stack((rng.permutation(old_labels[:, 0]),
                                    rng.permutation(old_labels[:, 1])))
        lookup[f"frequency_matched_{i}"] = coefficients(x, marginal)
        fresh = [states[j] for j in rng.integers(len(states), size=n)]
        tokens, _, coords = examples(fresh, rng)
        fresh_x, _, _ = features(candidate.base.model, tokens)
        lookup[f"fresh_{i}"] = coefficients(fresh_x, coords)
    summary, raw = {}, {}
    shared_forecast = None
    for name, c in lookup.items():
        for module, w in ((candidate.width, c[0]), (candidate.count, c[1])):
            module.weight.copy_(torch.from_numpy(w[:-1]))
            module.bias.copy_(torch.as_tensor(w[-1]))
        values, data = score(candidate, "dev", seed=12502)
        raw[f"{name}_logits"] = data["logits"]
        raw[f"{name}_coefficients"] = c
        summary[name] = values
        key = str(data["forecast_logits_sha256"])
        if shared_forecast is None:
            shared_forecast = key
            raw["tokens"] = data["tokens"]
            raw["queries"] = data["query"]
            raw["labels"] = data["label"]
        assert key == shared_forecast
    families = {c: [key for key in summary if key == c or key.startswith(c+"_")]
                for c in ("genuine", "joint_shuffle", "frequency_matched",
                          "association_free", "fresh")}
    means = {family: {q: float(np.mean([summary[k][q]["accuracy"] for k in keys]))
                      for q in ("count", "remaining")} for family, keys in families.items()}
    np.savez_compressed(ART / "step125_history_outputs.npz", **raw)
    save_json("step125_history_controls", {"means": means, "trials": summary, "linear_solves": 48,
        "labelled_fresh_examples": 1344, "historical_reencoded_examples": 168,
        "eval_recurrent_examples": len(lookup)*1330, "eval_classifier_rows": len(lookup)*5320,
        "incumbent_forecast_sha256": shared_forecast, "cpu_s": time.process_time()-cpu,
        "wall_s": time.perf_counter()-wall})
    print(means)


if __name__ == "__main__":
    configure()
    run()
