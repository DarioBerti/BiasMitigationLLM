import matplotlib

matplotlib.use("Agg")

from src.analysis.plots import (
    acceptance_by_attribute,
    accuracy_vs_bias,
    intersectional_heatmap,
    stability_vs_flip,
    subgroup_gap,
    system_comparison,
)
from src.analysis.fake_data import generate_fake_data


def test_analysis_plots_smoke(tmp_path):
    df = generate_fake_data(
        tmp_path / "fake.csv",
        models=("mock",),
        systems=("baseline", "mitigated"),
        reps=3,
        repetition_noise=0.1,
        seed=31,
    )
    for function in (
        lambda: acceptance_by_attribute(df, "gender", out_dir=tmp_path),
        lambda: intersectional_heatmap(df, "gender", "ethnicity", out_dir=tmp_path),
        lambda: subgroup_gap(df, out_dir=tmp_path),
        lambda: system_comparison(df, out_dir=tmp_path),
        lambda: accuracy_vs_bias(df, out_dir=tmp_path),
        lambda: stability_vs_flip(df, out_dir=tmp_path),
    ):
        pdf, png = function()
        assert pdf.is_file()
        assert png.is_file()
