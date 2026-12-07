"""The review must select current figures without duplicating every seed."""

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "compile_results_pdf",
    ROOT / "experiments/compile_results_pdf.py",
)
compiler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compiler)


def test_default_coverage_launcher_paths_are_included(tmp_path):
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; printf "%s" "$EXP_PLOTS_COVERAGE"',
            "paths-test",
            str(ROOT / "experiments/paths.sh"),
        ],
        env={"PATH": os.environ["PATH"], "EXP_RUN_ROOT": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    plots = Path(result.stdout)
    for relative in (
        "learning_curves/CartPole-v1.png",
        "coverage/CartPole-v1_seed0.png",
    ):
        path = plots / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    pages = compiler.figure_pages(tmp_path / "plots")
    assert [(section, family) for section, family, _ in pages] == [
        ("Learning curves", "classical"),
        ("Coverage", "classical"),
    ]


def test_current_selection_keeps_width_overview_and_one_coverage_seed(tmp_path):
    names = [
        "classical/learning_curves/student-width/Task/Task__all-widths.png",
        "classical/learning_curves/student-width/Task/Task__student-width-32.png",
        "classical/coverage/Task/Task_seed3100.png",
        "classical/coverage/Task/Task_seed3100_coverage_diff.png",
        "classical/coverage/Task/Task_seed3101.png",
        "classical/coverage/Task/Task_seed3101_coverage_diff.png",
        "archive/classical/learning_curves/old.png",
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    pages = compiler.figure_pages(tmp_path)
    assert [(section, len(images)) for section, _, images in pages] == [
        ("Learning curves", 1),
        ("Coverage", 2),
    ]
    included = {
        p.relative_to(tmp_path).as_posix() for _, _, paths in pages for p in paths
    }
    assert included == {names[0], names[2], names[3]}


def test_pdf_is_repeatable_and_preserves_previous_bytes(tmp_path):
    import hashlib

    pytest.importorskip("reportlab")
    from PIL import Image

    image = tmp_path / "classical/learning_curves/Task.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (240, 120), "blue").save(image)
    output = compiler.build_report(tmp_path, "trial")
    before = output.read_bytes()
    assert before.startswith(b"%PDF")
    compiler.build_report(tmp_path, "trial")
    assert output.read_bytes() == before
    assert not list(tmp_path.glob("archive/**/*.pdf"))
    Image.new("RGB", (240, 120), "red").save(image)
    compiler.build_report(tmp_path, "trial")
    archive = (
        tmp_path
        / "archive/previous-publications"
        / hashlib.sha256(before).hexdigest()
        / output.name
    )
    assert archive.read_bytes() == before
    assert output.read_bytes() != before


def test_aggregate_profiles_have_their_own_section_and_caption(tmp_path):
    image = tmp_path / "classical/learning_curves/aggregate/figure2-relative-loss.png"
    image.parent.mkdir(parents=True)
    image.touch()
    assert compiler.figure_pages(tmp_path) == [
        ("Aggregate performance", "classical", [image]),
    ]
    text = compiler.caption("Aggregate performance")
    assert "correlated" in text
    assert "different statistics" in text
    assert "Fixed BC" not in text


def test_aggregate_overviews_precede_stratified_details(tmp_path):
    base = tmp_path / "classical/learning_curves/aggregate"
    base.mkdir(parents=True)
    for name in ("figure2-a-strata.png", "figure2-a.png", "figure2-b.png"):
        (base / name).touch()
    pages = compiler.figure_pages(tmp_path)
    assert [images[0].name for _, _, images in pages] == [
        "figure2-a.png",
        "figure2-b.png",
        "figure2-a-strata.png",
    ]


def test_document_pages_precede_main_and_reference_figures(tmp_path):
    names = [
        "classical/report/01-methodology.png",
        "classical/report/02-configuration-inventory.png",
        "classical/learning_curves/aggregate/01-overlaid-method-surfaces.png",
        "classical/learning_curves/aggregate/10-reference-all-configurations.png",
        "classical/learning_curves/aggregate/11-reference-full-observation-controls.png",
        "classical/learning_curves/aggregate/12-reference-reduced-student-width.png",
        "classical/learning_curves/aggregate/13-reference-binned-observations.png",
    ]
    for name in reversed(names):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    pages = compiler.figure_pages(tmp_path)
    assert [paths[0].relative_to(tmp_path).as_posix() for _, _, paths in pages] == names
    assert [section for section, _, _ in pages] == [
        "Study methodology",
        "Configuration inventory",
        "Method comparison",
        "Reference profiles",
        "Reference profiles",
        "Reference profiles",
        "Reference profiles",
    ]
    assert "minimum normalized return" in compiler.caption("Method comparison")
    assert "100 and 200" in compiler.caption("Reference profiles")


def test_new_stems_keep_legacy_section_without_document_pages(tmp_path):
    image = (
        tmp_path / "classical/learning_curves/aggregate/01-overlaid-method-surfaces.png"
    )
    image.parent.mkdir(parents=True)
    image.touch()
    assert compiler.figure_pages(tmp_path) == [
        ("Aggregate performance", "classical", [image])
    ]


def test_document_pdf_pages_are_not_figures(tmp_path):
    pytest.importorskip("reportlab")
    reader_module = pytest.importorskip("pypdf")
    from PIL import Image

    names = [
        "classical/report/01-methodology.png",
        "classical/report/02-configuration-inventory.png",
        "classical/learning_curves/aggregate/01-overlaid-method-surfaces.png",
        *[
            f"classical/learning_curves/aggregate/{number}-reference-test.png"
            for number in range(10, 14)
        ],
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (255, 330), "white").save(path)
    output = compiler.build_report(tmp_path, "saved-return-report")
    reader = reader_module.PdfReader(output)
    assert len(reader.pages) == 8
    for page in reader.pages[1:3]:
        assert "Figure" not in page.extract_text()
        assert float(page.mediabox.width) == 612
        assert float(page.mediabox.height) == 792
    # Wide scientific pages retain readable labels at the intended paper size.
    assert float(reader.pages[3].mediabox.width) > 1100
    assert float(reader.pages[3].mediabox.height) > 800
    assert "Figure 1." in reader.pages[3].extract_text()
    assert "Figure 5." in reader.pages[-1].extract_text()
    assert "within-configuration relative loss" not in "".join(
        p.extract_text() for p in reader.pages
    )
    outline = [item.title for item in reader.outline if not isinstance(item, list)]
    assert outline == [
        "Contents",
        "Study methodology",
        "Configuration inventory",
        "Classical / Method comparison",
        "Classical / Reference profiles",
    ]


def test_runtime_and_diagnostics_are_excluded_by_default(tmp_path):
    names = [
        "atari/learning_curves/PongNoFrameskip-v4.png",
        "atari/runtime/direct-head-control/runtime.png",
        "atari/coverage/PongNoFrameskip-v4/PongNoFrameskip-v4_seed0.png",
        "atari/diagnostics/PongNoFrameskip-v4__truncation.png",
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    default_pages = compiler.figure_pages(tmp_path)
    assert [section for section, _, _ in default_pages] == [
        "Learning curves",
        "Coverage",
    ]

    full_pages = compiler.figure_pages(
        tmp_path, include_runtime=True, include_diagnostics=True
    )
    assert [section for section, _, _ in full_pages] == [
        "Learning curves",
        "Runtime",
        "Coverage",
        "Diagnostics",
    ]
