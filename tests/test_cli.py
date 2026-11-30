import numpy as np
import pandas as pd

from hindsight.cli import main


def _write(tmp_path, body):
    (tmp_path / "feat.py").write_text("import pandas as pd\n" + body)
    rng = np.random.default_rng(0)
    pd.DataFrame({"close": 100 + rng.normal(0, 1, 400).cumsum()}).to_csv(tmp_path / "d.csv", index=False)
    return str(tmp_path / "feat.py"), str(tmp_path / "d.csv")


def test_cli_exit_codes(tmp_path, capsys):
    f, d = _write(tmp_path, "def good(df):\n    return df['close'].pct_change()\n"
                            "def bad(df):\n    return df['close'].shift(-3)\n")
    assert main(["check", f + ":good", d]) == 0
    assert main(["check", f + ":bad", d]) == 1
    assert "LOOK-AHEAD DETECTED" in capsys.readouterr().out
