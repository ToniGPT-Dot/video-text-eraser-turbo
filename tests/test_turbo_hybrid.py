"""Regression coverage for selecting references near a shot cut."""
import unittest
from collections import deque

import numpy as np

from backend.inpaint.hybrid import Bank, Sample


class ReferenceSelectionTests(unittest.TestCase):
    def test_incompatible_color_cast_is_rejected_for_all_reference_types(self):
        field = (25, 50, 20, 200)
        warm = np.full((120, 320, 3), (55, 80, 145), dtype=np.uint8)
        cool = np.full((120, 320, 3), (145, 80, 55), dtype=np.uint8)
        mask = np.zeros(warm.shape[:2], dtype=np.uint8)
        mask[25:50, 20:200] = 255
        target = Sample(25, warm, mask, field)
        same_shot = Sample(17, warm, mask, field)
        same_shot_clean = Sample(10, warm, None, field)
        other_shot_clean = Sample(31, cool, None, field)
        other_shot_captioned = Sample(33, cool, mask, field)

        bank = Bank.__new__(Bank)
        bank.limit, bank.fast, bank.step = 40, 20, 2
        bank.samples = deque((same_shot, same_shot_clean, other_shot_clean, other_shot_captioned))
        clean, near = bank.choose(target)

        self.assertEqual(clean, [same_shot_clean])
        self.assertEqual(near, [same_shot])


if __name__ == "__main__":
    unittest.main()
