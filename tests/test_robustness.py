"""Controlled sensor inputs for a fixed detector and unchanged annotations."""
import unittest
from copy import deepcopy

import numpy as np

from tefed.robustness import PRESETS, apply_hard_preset, hard_preset


class HardPresetTests(unittest.TestCase):
    def setUp(self):
        self.sample = dict(id="frame", rgb=np.full((32, 32, 3), 127, np.uint8),
                           depth=np.ones((32, 32), np.float32), nir=np.full((32, 32), 128, np.uint8),
                           depth_validity=np.ones((32, 32), bool), meta={"pad": [0, 0]},
                           targets=[{"class_id": 0, "box": [.1, .2, .8, .9]}])
        self.sample["depth_validity"][0] = False
        self.sample["depth"][0] = 0

    def test_all_presets_are_label_independent_and_leave_source_unchanged(self):
        original = deepcopy(self.sample)
        self.assertEqual(len(PRESETS), 23)
        for name in PRESETS:
            with self.subTest(name=name):
                out = apply_hard_preset(self.sample, name, 17)
                other = apply_hard_preset(dict(self.sample, targets=[]), name, 17)
                self.assertEqual(out["targets"], original["targets"])
                for key in ("rgb", "nir", "depth", "depth_validity"):
                    np.testing.assert_array_equal(out[key], other[key])
                    np.testing.assert_array_equal(self.sample[key], original[key])
                self.assertEqual(self.sample["meta"], original["meta"])
                self.assertEqual(out["meta"]["hard_input"]["preset"], name)

    def test_shared_dropout_masks_preserve_invalid_pixels(self):
        mild = apply_hard_preset(self.sample, "depth_dropout=0.1", 0)
        severe = apply_hard_preset(self.sample, "depth_dropout=0.4", 0)
        self.assertFalse(mild["depth_validity"][0].any())
        self.assertFalse((severe["depth_validity"] & ~mild["depth_validity"]).any())
        self.assertLess(severe["depth"].sum(), mild["depth"].sum())
        np.testing.assert_array_equal(severe["depth"] > 0, severe["depth_validity"])
        other = apply_hard_preset(self.sample, "depth_dropout=0.4", 1)
        self.assertFalse(np.array_equal(severe["depth"], other["depth"]))

    def test_noise_uses_sensor_units_and_shared_draw(self):
        mild = apply_hard_preset(self.sample, "nir_noise=0.02", 42)["nir"].astype(float) - 128
        severe = apply_hard_preset(self.sample, "nir_noise=0.04", 42)["nir"].astype(float) - 128
        self.assertAlmostEqual(mild.std(), .02 * 255, delta=.5)
        self.assertLessEqual(np.max(np.abs(2 * mild - severe)), 1)

    def test_brightness_blur_and_modality_policy(self):
        out = apply_hard_preset(self.sample, "brightness=0.75", 19)
        self.assertEqual(out["rgb"][0, 0, 0], 95)
        self.sample["rgb"][:] = 0
        self.sample["rgb"][0, 1, 0] = 255
        image = apply_hard_preset(self.sample, "blur=1", 2)["rgb"]
        self.assertEqual(image[0, 0, 0], 49)  # reflected neighbor on both sides
        self.assertFalse(image[:, 5:].any())
        out = apply_hard_preset(self.sample, "modalities=rgb+nir", 19)
        self.assertIsNone(out["depth"])
        self.assertIsNone(out["depth_validity"])
        self.assertEqual(out["enabled_modalities"], ["RGB", "NIR"])

    def test_invalid_and_inapplicable_inputs(self):
        self.assertIsNone(hard_preset({}))
        for name in ("blur=-1", "AP=0.8", "depth_dropout=0.2", "modalities=rgb", 1):
            with self.assertRaises(ValueError):
                hard_preset({"task": "dronevehicle", "evaluation": {"hard_preset": name}})
        with self.assertRaises(ValueError):
            hard_preset({"evaluation": {"views": ["unseen"], "hard_preset": "blur=1"}})
        with self.assertRaises(ValueError):
            apply_hard_preset(dict(self.sample, depth=None), "depth_dropout=0.2", 1)
