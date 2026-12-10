"""Compile the current plot view into a bookmarked results PDF.

Run this on the execution machine after plotting, or use the automatic
publication option in publish_plot_view.py. Only rendered images are read.
"""

import argparse
import hashlib
import itertools
import os
import re
import tempfile
from pathlib import Path

OUTPUT_NAME = "imitation_learning_experiment_results.pdf"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
SEED_PATTERN = re.compile(r"_seed(\d+)")
DOCUMENT_PAGES = {
    "01-methodology": "Study methodology",
    "02-configuration-inventory": "Configuration inventory",
}


def figure_pages(root, *, include_runtime=False, include_diagnostics=False):
    """Select current figures, grouping tasks and keeping coverage legible."""
    pages = []
    final_report = any(
        (root / family / "report" / (stem + ".png")).is_file()
        for family in ("classical", "atari", "llm")
        for stem in DOCUMENT_PAGES
    )
    for family in ("classical", "atari", "llm"):
        base = root / family
        for stem, section in DOCUMENT_PAGES.items():
            path = base / "report" / (stem + ".png")
            if path.is_file():
                pages.append((section, family, [path]))
        learning = sorted((base / "learning_curves").rglob("*"))
        images = [p for p in learning if p.suffix.lower() in IMAGE_SUFFIXES]
        comparisons = [p for p in images if p.stem.startswith("annotation-cost-")]

        def comparison_order(path):
            width = re.fullmatch(r"annotation-cost-w(\d+)", path.stem)
            return (0, -int(width[1])) if width else (1, path.as_posix())

        for path in sorted(comparisons, key=comparison_order):
            pages.append(("Annotation efficiency", family, [path]))
        remaining = [p for p in images if p not in comparisons]
        # The all-widths figure already contains every individual width.
        remaining = [
            p
            for p in remaining
            if "__student-width-" not in p.stem
            or not p.with_name(
                p.name.split("__student-width-")[0] + "__all-widths.png"
            ).is_file()
        ]
        for parent, group in itertools.groupby(remaining, key=lambda p: p.parent):
            group = list(group)
            if "aggregate" in parent.parts:
                group.sort(key=lambda p: (p.stem.endswith("-strata"), p.name))
            # Full and masked three-metric figures stay together.
            if "state-binning" in parent.parts:
                pages.append(("State binning", family, group))
            else:
                for path in group:
                    section = (
                        "Aggregate performance"
                        if "aggregate" in parent.parts
                        else "Learning curves"
                    )
                    if final_report and section == "Aggregate performance":
                        if path.stem == "01-overlaid-method-surfaces":
                            section = "Method comparison"
                        elif re.match(r"1[0-3]-reference-", path.stem):
                            section = "Reference profiles"
                    pages.append((section, family, [path]))

        if include_runtime or family == "llm":
            runtime = sorted(
                p
                for p in (base / "runtime").rglob("*")
                if p.suffix.lower() in IMAGE_SUFFIXES
            )
            for index in range(0, len(runtime), 2):
                pages.append(("Runtime", family, runtime[index : index + 2]))

        coverage = sorted(
            p
            for p in (base / "coverage").rglob("*")
            if p.suffix.lower() in IMAGE_SUFFIXES
        )
        seeds = {}
        for path in coverage:
            match = SEED_PATTERN.search(path.stem)
            if match:
                key = (path.parent, path.stem[: match.start()])
                seeds[key] = min(seeds.get(key, int(match[1])), int(match[1]))
        selected = []
        for path in coverage:
            match = SEED_PATTERN.search(path.stem)
            if match:
                key = (path.parent, path.stem[: match.start()])
                if int(match[1]) != seeds[key]:
                    continue
            selected.append(path)
        for parent, group in itertools.groupby(selected, key=lambda p: p.parent):
            group = list(group)
            for index in range(0, len(group), 2):
                pages.append(("Coverage", family, group[index : index + 2]))

        if include_diagnostics or family == "llm":
            diagnostics = sorted(
                p
                for p in (base / "diagnostics").rglob("*")
                if p.suffix.lower() in IMAGE_SUFFIXES
            )
            for path in diagnostics:
                pages.append(("Diagnostics", family, [path]))
    return pages


FAMILY_LABELS = {"llm": "LLM"}

LLM_CAPTIONS = {
    "opd_switching_overview": (
        "Reader guide. A is the step-axis switching test (Thinking Machines Fig. 9 analog): "
        "every arm runs the full step budget, and R3/R4 fork their parent checkpoint (star) "
        "at the dashed switch step so earlier steps are identical to the parent. B re-plots "
        "the same evaluations against cumulative GPU training wall-clock (evaluation excluded); "
        "endpoints differ because per-step cost differs across caps. C shows supervised tokens "
        "per step: once natural end-of-turn emission collapses, full-cap rollouts always hit "
        "the cap and carry more tokens and seconds per step. D splits reverse KL on fixed "
        "probes into early positions (trained under both caps) and late positions (trained "
        "only under the full cap). Single seed; interpret differences smaller than the "
        "step-to-step evaluation swing cautiously."
    ),
    "parallel_speedup_breakdown": (
        "Controlled runtime benchmark and per-phase wall-clock breakdown. A shows pre-training "
        "step-0 throughput across rollout caps at matched tokens per step relative to the full "
        "cap. B breaks down mean seconds per step across vLLM rollout, teacher logprob scoring, "
        "student training update, and weight synchronization (step-0 benchmark bars use matched "
        "tokens, while training-run bars average actual unequal tokens per step, with post-switch "
        "means for R3 and R4). C reports step-0 response length percentiles against each cap."
    ),
    "sync_and_loss_health": (
        "Per-step training diagnostics (thin traces = raw steps, thick curves = 10-step "
        "rolling means; dashed line = switch step). A verifies vLLM vs. trainer logprob sync "
        "MAE stays well below threshold. B plots batch reverse KL on each run's own rollouts; "
        "partial-cap batches contain only early token positions, where teacher mismatch is "
        "higher (compare Fig. 1D). C shows sustained supervised tokens per second across caps. "
        "D tracks natural evaluation completion rate."
    ),
}


def caption(section, final_report=False, family=None, stem=None):
    """Explain the review selection without inferring numerical findings."""
    if family == "llm":
        if stem in LLM_CAPTIONS:
            return LLM_CAPTIONS[stem]
    if final_report and section == "Aggregate performance":
        return (
            "Saved normalized episode returns for Stagger and BC-prefix. "
            "The axes identify the training-example count and minimum return. "
            "Read the study methodology and configuration inventory for the "
            "measurement definitions and source budgets."
        )
    if section == "Method comparison":
        return (
            "Overlaid Stagger and BC-prefix surfaces. Height counts configurations "
            "at or above the indicated minimum normalized return."
        )
    if section == "Reference profiles":
        return (
            "Configurations at or above each minimum normalized return, shown at "
            "100 and 200 training examples and each configuration's final recorded budget."
        )
    return {
        "Annotation efficiency": (
            "BC-prefix and interactive learning at matched training annotation budgets. "
            "Any crossing ratio refers to the first logged seed-mean crossing shown in the source figure."
        ),
        "State binning": (
            "Full and binned observations are shown together. Return, disagreement, and "
            "cross-entropy use the definitions, seed aggregation, masks, and budgets printed in the figures."
        ),
        "Learning curves": (
            "Student capacity or environment learning curves. Fixed BC is a terminal-budget "
            "reference. The figure records the methods, observations, budgets, and seed aggregation."
        ),
        "Aggregate performance": (
            "Empirical cumulative performance profiles. Each configuration is counted after "
            "averaging its training seeds; configurations sharing an environment are correlated. "
            "Read the printed normalization and cutoff: within-configuration relative loss "
            "and expert/random-normalized return shortfall are different statistics."
        ),
        "Runtime": (
            "Observed runtime from the execution machine. Read each figure's units, "
            "method labels, and acquisition accounting."
        ),
        "Coverage": (
            "Representative coverage at the lowest available training seed in each task and arm. "
            "Arrival maps and overlap maps are separate figures on the existing feature embedding. "
            "Every training seed remains available in the coverage directory."
        ),
        "Diagnostics": "Training diagnostics from the same published run.",
    }[section]


def build_report(
    plots_dir, run_id, *, include_runtime=False, include_diagnostics=False
):
    """Write a deterministic review PDF and preserve any older PDF bytes."""
    from PIL import Image, ImageChops
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A3, landscape, letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph
    from xml.sax.saxutils import escape

    root = Path(plots_dir)
    pages = figure_pages(
        root,
        include_runtime=include_runtime,
        include_diagnostics=include_diagnostics,
    )
    if not pages:
        raise ValueError("No current plot images were found")
    output = root / OUTPUT_NAME
    descriptor, name = tempfile.mkstemp(
        prefix=".results-", suffix=".pdf", dir=str(root)
    )
    os.close(descriptor)
    temporary = Path(name)
    text_style = ParagraphStyle(
        "caption",
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=HexColor("#334155"),
    )
    sections = []
    final_report = any(section in DOCUMENT_PAGES.values() for section, _, _ in pages)

    def section_label(section, family):
        return (
            section
            if section in DOCUMENT_PAGES.values()
            else FAMILY_LABELS.get(family, family.capitalize()) + " / " + section
        )

    for section, family, _ in pages:
        label = section_label(section, family)
        if label not in sections:
            sections.append(label)
    try:
        pdf = canvas.Canvas(
            str(temporary), pagesize=landscape(letter), invariant=1, pageCompression=1
        )
        pdf.setTitle("Imitation learning experiment results | " + run_id)
        pdf.setAuthor("Imitation learning experiments")
        llm_only = all(fam == "llm" for _, fam, _ in pages)
        has_runtime = include_runtime or any(sec == "Runtime" for sec, _, _ in pages)
        has_coverage = any(sec == "Coverage" for sec, _, _ in pages)

        def _join_items(items):
            if not items:
                return ""
            if len(items) == 1:
                return items[0]
            if len(items) == 2:
                return f"{items[0]} and {items[1]}"
            return ", ".join(items[:-1]) + f", and {items[-1]}"

        default_sections = ["learning curves"]
        if has_runtime:
            default_sections.append("runtime")
        if has_coverage:
            default_sections.append("representative coverage")
        if include_diagnostics or llm_only:
            default_sections.append("diagnostics")
        subject_summary = _join_items(default_sections)
        pdf.setSubject(
            "Study methodology, configuration inventory, and saved return comparisons"
            if final_report
            else (
                "LLM on-policy distillation switching pilot: learning curves, runtime speedup, and diagnostics"
                if llm_only
                else subject_summary.capitalize()
            )
        )
        width, height = landscape(letter)
        margin = 28

        def paragraph(text, x, top, available_width, style=text_style):
            block = Paragraph(escape(text), style)
            _, block_height = block.wrap(available_width, height)
            block.drawOn(pdf, x, top - block_height)
            return block_height

        def frame(title, page_number, total):
            pdf.setFillColor(HexColor("#0f172a"))
            title_style = ParagraphStyle(
                "title",
                fontName="Helvetica-Bold",
                fontSize=14,
                leading=16,
            )
            paragraph(title, margin, height - 20, width - 2 * margin, title_style)
            pdf.setFont("Helvetica", 9)
            pdf.setFillColor(HexColor("#475569"))
            pdf.drawString(margin, height - 66, run_id)
            pdf.drawRightString(width - margin, 18, f"{page_number} / {total}")
            pdf.drawString(margin, 18, "Imitation learning experiment results")

        total = len(pages) + 1
        frame("Experiment results", 1, total)
        aggregate_only = all(
            section == "Aggregate performance" for section, _, _ in pages
        )
        followed_by = []
        if has_runtime:
            followed_by.append("runtime")
        if has_coverage:
            followed_by.append("representative coverage")
        if include_diagnostics or llm_only:
            followed_by.append("diagnostics")
        followed_summary = _join_items(followed_by)
        followed_clause = (
            f", followed by {followed_summary}" if followed_summary else ""
        )
        overview = (
            "Saved-result comparisons of Stagger and BC-prefix. Start with the study "
            "methodology and configuration inventory, then read the main comparison "
            "and reference curves in the order listed below."
            if final_report
            else (
                "Aggregate performance profiles computed from saved source studies. "
                "The figures state their normalization, label budget and configuration counts. "
                "Correlated configurations are descriptive comparison units."
                if aggregate_only
                else (
                    "LLM On-Policy Distillation (OPD) switching pilot comparing full-cap vs. "
                    "parallel partial-cap rollouts and mid-training regime switches"
                    f"{followed_clause}. Each figure carries reader footnotes and section captions."
                    if llm_only
                    else f"A review of the current published plots. Learning curves and annotation comparisons "
                    f"appear first{followed_clause}. "
                    "Each figure keeps its original legends and scientific labels. Automatic return views can differ across tasks and conditions; read the panel axes."
                )
            )
        )
        paragraph(
            overview,
            margin,
            height - 90,
            width - 2 * margin,
        )
        if not final_report:
            paragraph(
                (
                    "Original learning curves, runtime and per-seed coverage remain in the source-study reports. "
                    "This aggregate analysis introduces no new training or evaluation runs."
                    if aggregate_only
                    else (
                        "Coverage includes the lowest available seed per task and arm. Open the adjacent "
                        "coverage directory for every seed. Archives and superseded plots are excluded."
                        if has_coverage
                        else "Includes current learning curves, runtime speedup breakdown, and training health "
                        "diagnostics. Archives and superseded plots are excluded."
                    )
                ),
                margin,
                height - 145,
                width - 2 * margin,
            )
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(margin, height - 200, "Contents")
        first_pages = {}
        for number, (section, family, _) in enumerate(pages, start=2):
            first_pages.setdefault(section_label(section, family), number)
        for index, (label, number) in enumerate(first_pages.items()):
            y = height - 225 - 22 * index
            pdf.setFont("Helvetica", 10)
            pdf.drawString(margin + 6, y, label)
            pdf.drawRightString(width - margin, y, str(number))
            pdf.linkAbsolute(
                label,
                f"section-{sections.index(label)}",
                (margin, y - 3, width - margin, y + 12),
            )
        pdf.bookmarkPage("contents")
        pdf.addOutlineEntry("Contents", "contents", level=0)
        pdf.showPage()

        seen = set()
        figure_number = 0
        for number, (section, family, paths) in enumerate(pages, start=2):
            is_document = section in DOCUMENT_PAGES.values()
            wide_figure = section in {
                "Coverage",
                "Method comparison",
                "Reference profiles",
            }
            width, height = landscape(A3 if wide_figure else letter)
            if is_document:
                width, height = letter
            pdf.setPageSize((width, height))
            label = section_label(section, family)
            title = section
            if len(paths) == 1:
                title += " / " + paths[0].stem.replace("__", " / ").replace("_", " ")
            if not is_document:
                frame(title, number, total)
            if label not in seen:
                key = f"section-{sections.index(label)}"
                pdf.bookmarkPage(key)
                pdf.addOutlineEntry(label, key, level=0)
                seen.add(label)
            if is_document:
                # Rendered document pages already contain their typography and margins.
                # Preserve the entire page, without figure numbers or captions.
                with Image.open(paths[0]) as source:
                    ratio = min(width / source.width, height / source.height)
                    draw_width = source.width * ratio
                    draw_height = source.height * ratio
                    pdf.drawImage(
                        ImageReader(source.convert("RGB")),
                        (width - draw_width) / 2,
                        (height - draw_height) / 2,
                        draw_width,
                        draw_height,
                    )
                pdf.showPage()
                continue
            figure_number += 1
            figure_key = f"figure-{figure_number}"
            pdf.bookmarkPage(figure_key)
            pdf.addOutlineEntry(
                f"Figure {figure_number}: " + paths[0].stem, figure_key, level=1
            )
            # Each source is preserved as one image, with whitespace trimmed.
            caption_text = f"Figure {figure_number}. " + caption(
                section,
                final_report=final_report,
                family=family,
                stem=paths[0].stem,
            )
            cap_style = (
                ParagraphStyle(
                    "llm_caption", parent=text_style, fontSize=8.3, leading=10.4
                )
                if family == "llm"
                else text_style
            )
            cap_block = Paragraph(escape(caption_text), cap_style)
            _, cap_height = cap_block.wrap(width - 2 * margin, height)
            image_top = height - 80
            image_bottom = max(116, 74 + cap_height)
            gap = 12
            slot_height = (image_top - image_bottom - gap * (len(paths) - 1)) / len(
                paths
            )
            for index, path in enumerate(paths):
                with Image.open(path) as source:
                    img = source.convert("RGB")
                    difference = ImageChops.difference(
                        img, Image.new("RGB", img.size, "white")
                    )
                    box = difference.getbbox()
                    if box:
                        img = img.crop(box)
                    if section == "Coverage":
                        slot_width = (
                            width - 2 * margin - gap * (len(paths) - 1)
                        ) / len(paths)
                        slot_top = image_top
                        slot_bottom = image_bottom
                        slot_left = margin + index * (slot_width + gap)
                    else:
                        slot_width = width - 2 * margin
                        slot_top = image_top - index * (slot_height + gap)
                        slot_bottom = slot_top - slot_height
                        slot_left = margin
                    ratio = min(
                        slot_width / img.width, (slot_top - slot_bottom) / img.height
                    )
                    draw_width, draw_height = img.width * ratio, img.height * ratio
                    x = slot_left + (slot_width - draw_width) / 2
                    y = (slot_bottom + slot_top - draw_height) / 2
                    pdf.drawImage(ImageReader(img), x, y, draw_width, draw_height)
            cap_block.drawOn(pdf, margin, image_bottom - 10 - cap_height)
            source_text = "Sources: " + ", ".join(
                p.relative_to(root).as_posix() for p in paths
            )
            source_style = ParagraphStyle(
                "source", parent=text_style, fontSize=6.5, leading=8
            )
            paragraph(source_text, margin, 52, width - 2 * margin, source_style)
            pdf.showPage()
        pdf.save()
        if output.exists():
            previous = hashlib.sha256(output.read_bytes()).hexdigest()
            if previous == hashlib.sha256(temporary.read_bytes()).hexdigest():
                temporary.unlink()
                return output
            archive = root / "archive/previous-publications" / previous / OUTPUT_NAME
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                archive.write_bytes(output.read_bytes())
        os.replace(str(temporary), str(output))
        return output
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    """Compile plots already rendered on the execution machine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--include-runtime",
        action="store_true",
        help="Include the runtime section in the compiled PDF.",
    )
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="Include the diagnostics section in the compiled PDF.",
    )
    args = parser.parse_args()
    print(
        build_report(
            args.plots_dir,
            args.run_id,
            include_runtime=args.include_runtime,
            include_diagnostics=args.include_diagnostics,
        )
    )


if __name__ == "__main__":
    main()
