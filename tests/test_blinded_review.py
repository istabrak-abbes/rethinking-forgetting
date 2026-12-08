import csv
from unittest.mock import patch
import pytest
from recoverable_forgetting.analysis.export_blinded_review import export


def test_export_is_unannotated_and_hides_condition(tmp_path):
    rows = [{"review_id": str(i), "prompt": "question", "gold_variants": ["answer"],
             "raw_completion": "response", "legacy": 1, "strict_first_line": i % 2,
             "target": "A", "source": "secret"} for i in range(6)]
    out = tmp_path / "review"
    with patch("recoverable_forgetting.analysis.export_blinded_review.collect", return_value=rows):
        assert export([], out, n=4) == {"population": 6, "uniform": 4, "disagreements": 3}
        with (out / "uniform.csv").open() as handle:
            exported = list(csv.DictReader(handle))
        assert len(exported) == 4
        assert all(r["judgment"] == r["reason"] == "" for r in exported)
        assert not {"legacy", "strict_first_line", "target", "source"} & exported[0].keys()
        with pytest.raises(FileExistsError):
            export([], out)
