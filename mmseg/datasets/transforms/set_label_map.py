from typing import Dict

from mmseg.registry import TRANSFORMS
from mmseg.datasets.transforms.base import BaseTransform


@TRANSFORMS.register_module()
class SetLabelMap(BaseTransform):
    """Set a custom label id mapping into results for LoadAnnotations.

    This enables merging classes (e.g., map {2: 1}) before loading masks.

    Args:
        mapping (Dict[int, int]): Mapping from old id to new id.
    """

    def __init__(self, mapping: Dict[int, int]):
        assert isinstance(mapping, dict) and len(mapping) > 0
        self.mapping = mapping

    def transform(self, results: Dict):
        results['label_map'] = self.mapping
        return results