import numpy as np

from src.features import FEATURE_NAMES, FEATURE_NAMES_CONTEXT, _neighbor_mean, build_split
from src.rubric import score_predictions, stratified_cap_indices


class TinyDataset:
    def __init__(self, n=2):
        rng = np.random.default_rng(281)
        self.items = []
        for i in range(n):
            image = rng.random((3, 224, 224), dtype=np.float32)
            mask = np.zeros((224, 224), dtype=np.int64)
            mask[:, 112:] = i + 1
            self.items.append({
                "image": image,
                "semantic_mask": mask,
                "instance_mask": np.zeros_like(mask),
                "sample_name": f"sample-{i}",
                "tile_name": f"tile-{i}",
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def test_feature_dimensions_and_metadata_align():
    X, y, metadata = build_split(TinyDataset(1), stain_normalize=False,
                                 context=True, return_metadata=True)
    assert X.shape == (196, len(FEATURE_NAMES_CONTEXT))
    assert len(FEATURE_NAMES) == 33
    assert len(FEATURE_NAMES_CONTEXT) == 66
    assert all(len(values) == len(y) for values in metadata.values())
    assert np.array_equal(metadata["patch_index"], np.arange(196))


def test_neighbor_context_excludes_invalid_sources():
    grid = np.ones((3, 3, 1), dtype=np.float32)
    grid[0, 0, 0] = 1000
    valid = np.ones((3, 3), dtype=bool)
    valid[0, 0] = False
    context = _neighbor_mean(grid, valid)
    assert context[1, 1, 0] == 1


def test_stratified_cap_is_deterministic_and_capped():
    y = np.repeat(np.arange(3), [2, 10, 20])
    first = stratified_cap_indices(y, 5, seed=1)
    second = stratified_cap_indices(y, 5, seed=1)
    assert np.array_equal(first, second)
    assert np.array_equal(np.bincount(y[first]), [2, 5, 5])


def test_metrics_report_background_and_biological_macro_f1():
    y = np.arange(15)
    scores = score_predictions(y, y)
    assert scores["macro_f1_all"] == 1
    assert scores["macro_f1_biological"] == 1
