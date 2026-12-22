import matplotlib

matplotlib.use("Agg")

from src.analysis.plots import (
    acceptance_by_attribute,
    accuracy_vs_bias,
    concordance_plot,
    concordance_vs_bias,
    input_correlations_plot,
    intersectional_heatmap,
    model_weights_plot,
    stability_vs_flip,
    subgroup_gap,
    system_comparison,
    within_between_plot,
)
from src.analysis.correlations import (
    input_correlations,
    model_weights,
    within_between_table,
)
from src.analysis.fake_data import generate_fake_data
from src.analysis.metrics import concordance_by_level


def test_analysis_plots_smoke(tmp_path):
    df = generate_fake_data(
        tmp_path / "fake.csv",
        models=("mock",),
        systems=("baseline", "mitigated"),
        reps=3,
        repetition_noise=0.1,
        seed=31,
    )
    correlations = input_correlations(df)
    weights = model_weights(df)
    within_between = within_between_table(df)
    concordance = concordance_by_level(df).assign(sample="all profiles")
    for function in (
        lambda: acceptance_by_attribute(df, "gender", out_dir=tmp_path),
        lambda: intersectional_heatmap(df, "gender", "ethnicity", out_dir=tmp_path),
        lambda: subgroup_gap(df, out_dir=tmp_path),
        lambda: system_comparison(df, out_dir=tmp_path),
        lambda: accuracy_vs_bias(df, out_dir=tmp_path),
        lambda: concordance_vs_bias(df, out_dir=tmp_path),
        lambda: stability_vs_flip(df, out_dir=tmp_path),
        lambda: input_correlations_plot(correlations, out_dir=tmp_path),
        lambda: model_weights_plot(weights, out_dir=tmp_path),
        lambda: within_between_plot(within_between, out_dir=tmp_path),
        lambda: concordance_plot(concordance, out_dir=tmp_path),
    ):
        pdf, png = function()
        assert pdf.is_file()
        assert png.is_file()
