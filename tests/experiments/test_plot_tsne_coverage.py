import numpy as np
import pytest

from imitation.data import serialize, types
from imitation.experiments.ftrl import coverage_data, plot_tsne_coverage


def _demo(root, algo, seed, rnd, n, d=4, val=0.0):
    obs = (val + np.random.RandomState(rnd).randn(n + 1, d)).astype(np.float32)
    traj = types.TrajectoryWithRew(
        obs=obs,
        acts=np.zeros(n, dtype=np.int64),
        infos=None,
        terminal=True,
        rews=np.zeros(n, dtype=np.float32),
    )
    dd = (
        coverage_data.scratch_demo_root(root, algo, "CartPole-v1", seed)
        / f"round-{rnd:03d}"
    )
    dd.mkdir(parents=True, exist_ok=True)
    serialize.save(dd / f"d-{rnd}.npz", [traj])


def test_build_and_plot_writes_png_and_cache(tmp_path):
    for rnd in range(3):
        _demo(tmp_path, "ftrl", 0, rnd, 40, val=float(rnd))
    _demo(tmp_path, "bc", 0, 0, 40, val=0.0)
    _demo(tmp_path, "bc_iid", 0, 0, 40, val=2.0)
    out = tmp_path / "plots" / "CartPole-v1.png"
    metrics = plot_tsne_coverage.build_and_plot(
        tmp_path,
        "CartPole-v1",
        0,
        out,
        perplexities=(15,),
        seeds=(0,),
        cap=8000,
    )
    assert out.exists()
    assert out.with_suffix(".npz").exists()  # embedding cache
    assert "ftrl" in metrics["coverage_2d"] and "bc" in metrics["coverage_2d"]
    assert "bc_iid" in metrics["coverage_2d"]


def test_build_and_plot_scaler_path_unchanged(tmp_path):
    # reuse the existing _demo helper in this file to write CartPole demos
    for rnd in range(3):
        _demo(tmp_path, "ftrl", 0, rnd, 40, val=float(rnd))
    _demo(tmp_path, "bc", 0, 0, 40, val=0.0)
    out = tmp_path / "plots" / "CartPole-v1.png"
    metrics = plot_tsne_coverage.build_and_plot(
        tmp_path, "CartPole-v1", 0, out, perplexities=(15,), seeds=(0,)
    )
    assert out.exists() and "ftrl" in metrics["coverage_2d"]


def test_cli_separates_dataset_seeds(tmp_path):
    for seed, count in ((0, 40), (1, 60)):
        for algo in ("bc", "ftrl"):
            _demo(tmp_path, algo, seed, 0, count)
        plot_tsne_coverage.main(
            [
                "--results-dir",
                str(tmp_path),
                "--env",
                "CartPole-v1",
                "--seed",
                str(seed),
                "--output-dir",
                str(tmp_path / "plots"),
                "--perplexity",
                "15",
                "--tsne-seed",
                "0",
                "1",
            ]
        )
        path = tmp_path / "plots" / f"CartPole-v1_seed{seed}.npz"
        with np.load(path) as saved:
            assert saved["dataset_seed"] == seed
            assert len(saved["features"]) == 2 * count
            assert saved["embedding_seed"] in (0, 1)



def test_bc_prefix_overlap_uses_only_selected_methods(tmp_path):
    for method in ("ftl", "bc_prefix", "bc_iid"):
        _demo(tmp_path, method, 0, 0, 40)
    out = tmp_path / "plots" / "CartPole-v1.png"
    metrics = plot_tsne_coverage.build_and_plot(
        tmp_path,
        "CartPole-v1",
        0,
        out,
        perplexities=(15,),
        algos=("ftl", "bc_prefix"),
    )
    assert set(metrics["training_counts"]) == {"ftl", "bc_prefix"}
    assert out.with_name("CartPole-v1_coverage_diff.png").is_file()


def test_display_labels_rename_methods_but_keep_keys():
    display = plot_tsne_coverage.display_algo
    assert display("ftl") == "Stagger"
    assert display("ftl w32") == "Stagger w32"
    assert display("bc_prefix") == "BC-prefix"
    assert display("bc_iid") == "bc_iid"
    # Data selection still uses the serialized keys.
    assert plot_tsne_coverage.COVERAGE_DIFF_SIDES["left"] == ("ftl",)


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, list(range(10))),
        ({"SEEDS": "3"}, [0, 1, 2]),
        ({"SEEDS": "10", "COVERAGE_SEEDS": "2 7"}, [2, 7]),
    ],
)
def test_coverage_script_seed_defaults_and_overrides(overrides, expected):
    """Full-run launchers and the standalone coverage helper cover the same seeds."""
    import os
    import subprocess
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "experiments/gen_coverage_viz.sh"
    assignment = next(
        line for line in script.read_text().splitlines()
        if line.startswith("DATASET_SEEDS=")
    )
    env = {
        k: v for k, v in os.environ.items()
        if k not in {"SEEDS", "COVERAGE_SEEDS"}
    }
    env.update(overrides)
    result = subprocess.run(
        ["bash", "-c", assignment + '\nprintf "%s" "$DATASET_SEEDS"'],
        env=env, text=True, capture_output=True, check=True,
    )
    assert list(map(int, result.stdout.split())) == expected
