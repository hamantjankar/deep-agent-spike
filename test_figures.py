"""Plain-assert tests for the figure check. Run: python test_figures.py"""
from figures import unsupported_figures

TOOL = "payer_group,denial_rate,denied_dollars\nMedicare,12.84,1250000.5\nCommercial,8.1,730000"


def test_exact_figures_pass():
    assert unsupported_figures("Medicare's denial rate is 12.84%.", TOOL) == []


def test_rounding_passes():
    assert unsupported_figures("Denied dollars were $1,250,000.50 and 8.1% for Commercial.", TOOL) == []


def test_suffix_passes():
    assert unsupported_figures("Commercial denied about $0.73M.", TOOL) == []


def test_invented_figure_fails():
    assert unsupported_figures("Medicare's denial rate is 14.2%.", TOOL) == ["14.2%"]


def test_user_figure_and_small_numbers_are_not_checked():
    assert unsupported_figures("Top 3 payers for 2024:", TOOL, user_text="show 2024") == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
