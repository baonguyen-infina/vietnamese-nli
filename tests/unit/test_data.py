import pytest

from vnli.lib.config import ConfigLoader, DatasetSpec
from vnli.lib.data import DataFingerprint, DatasetFactory, LabelSchema, ResumableSampler


def spec(name, count=1):
    return DatasetSpec(name, 512, {"train": count, "dev": count, "test": count},
                       {"train": "train.csv"})


class TestLabels:
    def test_canonical_order_matches_the_numeric_vinli_labels(self):
        assert [LabelSchema.decode(i) for i in range(3)] == [
            "entailment", "contradiction", "neutral"]
        assert LabelSchema.encode(" Neutral ") == LabelSchema.encode("2") == 2

    @pytest.mark.parametrize("value", ["other", "-1", 3, None, True, ""])
    def test_invalid_labels_are_rejected(self, value):
        with pytest.raises(ValueError):
            LabelSchema.encode(value)


class TestParsers:
    def test_vinli(self, tmp_path):
        raw = 'sentence1,sentence2,label\n"a, b",c,1\n'.encode("utf-8-sig")
        row = DatasetFactory.create(spec("vinli"), tmp_path).parse(raw, "train")[0]
        assert (row.premise, row.hypothesis, LabelSchema.decode(row.label)) == (
            "a, b", "c", "contradiction")

    def test_vimednli(self, tmp_path):
        row = DatasetFactory.create(spec("vimednli"), tmp_path).parse(
            b"sent1: p one sent2: h two\tneutral\n", "dev")[0]
        assert (row.premise, row.hypothesis, row.label) == ("p one", "h two", 2)

    def test_vianli_keeps_unicode_line_separators_inside_sentences(self, tmp_path):
        raw = '{"uid":"7","premise":"a\u2028b","hypothesis":"c","label":"entailment"}\n'
        rows = DatasetFactory.create(spec("vianli"), tmp_path).parse(raw.encode(), "test")
        assert len(rows) == 1 and rows[0].id == "7"

    def test_wrong_row_count_is_rejected(self, tmp_path):
        dataset = DatasetFactory.create(spec("vinli", count=2), tmp_path)
        dataset.download = lambda split: b"sentence1,sentence2,label\na,b,0\n"
        with pytest.raises(ValueError, match="expected 2"):
            dataset.load("train")


class TestDeterminism:
    def test_fingerprint_is_order_sensitive(self, paths):
        rows = DatasetFactory.create(ConfigLoader(paths).dataset("toy"), paths.data).load("dev")
        assert DataFingerprint.compute(rows) != DataFingerprint.compute(rows[::-1])

    def test_sampler_resumes_in_the_same_order(self):
        full, resumed = ResumableSampler(20, 42), ResumableSampler(20, 42)
        full.seek(3)
        resumed.seek(3, skip=8)
        assert list(full)[8:] == list(resumed)
        assert sorted(full) == list(range(20))


@pytest.mark.network
@pytest.mark.parametrize("name", ["vinli", "vimednli", "vianli"])
def test_pinned_datasets_match_the_expected_sizes(name, tmp_path):
    from vnli.lib.paths import ProjectPaths

    dataset = DatasetFactory.create(ConfigLoader(ProjectPaths()).dataset(name), tmp_path)
    for split in ("train", "dev", "test"):
        assert {item.label for item in dataset.load(split)} == {0, 1, 2}
