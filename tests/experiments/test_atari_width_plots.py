"""Width plots and coverage must not merge scientifically different cells."""

import json

import numpy as np

from imitation.experiments.ftrl import aggregate_runtime, coverage_data, plot_results


def test_runtime_filter_keeps_student_widths_separate(tmp_path):
    for w in (4, 32):
        (tmp_path / f"w{w}.json").write_text(
            json.dumps(
                dict(
                    env="PongNoFrameskip-v4",
                    algo="bc",
                    seed=0,
                    student_width=w,
                    elapsed_seconds=w,
                )
            )
        )
    df = aggregate_runtime.collect_runtimes(tmp_path, student_width=4)
    assert list(df.elapsed_seconds) == [4.0]


def test_coverage_widths_have_distinct_demo_roots(tmp_path):
    paths = [
        coverage_data.scratch_demo_root(
            tmp_path, "ftl", "PongNoFrameskip-v4", 0, student_width=w
        )
        for w in (32, 16, 8, 4)
    ]
    assert len(set(paths)) == 4
    assert "ftl_w4_" in str(paths[-1])


def test_cumulative_metrics_do_not_mix_widths():
    import pandas as pd

    df = pd.DataFrame(
        [
            dict(
                algo="ftl",
                env="PongNoFrameskip-v4",
                seed=0,
                round=r,
                student_width=w,
                rollout_cross_entropy=float(w),
                expert_self_ce=0.0,
            )
            for w in (4, 32)
            for r in (0, 1)
        ]
    )
    result = plot_results.compute_cumulative_loss(df)
    for w in (4, 32):
        np.testing.assert_array_equal(
            result[result.student_width == w].cum_loss, [w, 2 * w]
        )


def test_all_widths_overview_and_individual_figures_exist(tmp_path):
    inputs = tmp_path / "input"
    inputs.mkdir()
    for w in (32, 16, 8, 4):
        row = dict(
            algo="ftl",
            env="PongNoFrameskip-v4",
            seed=0,
            policy_mode="linear",
            student_width=w,
            teacher_width=64,
            config=dict(n_rounds=2, eval_episodes=50),
            baselines=dict(expert_self_ce=0.0),
            per_round=[
                dict(
                    round=r,
                    n_observations=r,
                    normalized_return=0.2 + r * 0.1,
                    disagreement_rate=0.8 - r * 0.1,
                    rollout_cross_entropy=1.0 - r * 0.1,
                )
                for r in (0, 1, 2)
            ],
        )
        (inputs / f"w{w}.json").write_text(json.dumps(row))
    df = plot_results.load_results(inputs)
    assert set(df.student_width) == {32, 16, 8, 4}
    paths = plot_results.plot_all(
        inputs, tmp_path / "plots", band="sem", flat_output=True
    )
    assert len(paths) == 5
    assert any(p.name == "PongNoFrameskip-v4__all-widths.png" for p in paths)
    assert all(p.is_file() for p in paths)


def test_fixed_bc_draws_across_seed_uncertainty():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from imitation.experiments.ftrl import plot_results

    fig, ax = plt.subplots()
    try:
        df = pd.DataFrame(
            dict(algo=["bc", "bc"], seed=[0, 1], normalized_return=[0.2, 0.8])
        )
        plot_results._draw_bc_hlines([ax], df, ["normalized_return"], band="sem")
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.5, 0.5])
        assert len(ax.patches) == 1
        points = ax.transData.inverted().transform(
            ax.patches[0].get_path().transformed(ax.patches[0].get_transform()).vertices
        )
        np.testing.assert_allclose([points[:, 1].min(), points[:, 1].max()], [0.2, 0.8])
    finally:
        plt.close(fig)
