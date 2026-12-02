"""BioHaloRa training recipe guards."""

import copy
import unittest

from biohalora.validate_config import _matches, _unique_object, read_config, validate_config


class ConfigTests(unittest.TestCase):
    def test_recipe_matches_local_evidence(self):
        result = validate_config(read_config())
        self.assertEqual(result["mode"], "static")
        self.assertFalse(result["runtime_validated"])

    def test_unknown_field_fails(self):
        config = read_config()
        config["imaginary_training_flag"] = True
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_wrong_types_and_ranges_fail(self):
        for key, value in (("bf16", "true"), ("lora_r", True), ("lora_r", 0),
                           ("max_length", 0), ("learning_rate", float("nan")),
                           ("learning_rate", -1), ("gradient_checkpointing_kwargs", {"use_reentrant": True})):
            with self.subTest(key=key, value=value):
                config = read_config()
                config[key] = value
                with self.assertRaises(ValueError):
                    validate_config(config)

    def test_eval_leakage_and_upload_refused(self):
        for key, value in (("dataset", ["biohalora/data/eval.jsonl"]), ("test_size", 0.1),
                           ("eval_strategy", "steps"), ("push_to_hub", True),
                           ("report_to", "wandb"), ("output_dir", "checkpoints")):
            config = copy.deepcopy(read_config())
            config[key] = value
            with self.assertRaises(ValueError):
                validate_config(config)

    def test_output_traversal_refused(self):
        config = read_config()
        config["output_dir"] = "/tmp/biohalora/../../workspace"
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_schema_type_matching(self):
        self.assertTrue(_matches(["q_proj"], list[str] | None))
        self.assertFalse(_matches([1], list[str] | None))
        self.assertFalse(_matches(True, int))
        self.assertFalse(_matches(float("inf"), float))

    def test_duplicate_keys_refused(self):
        with self.assertRaises(ValueError):
            _unique_object([("seed", 1), ("seed", 2)])


if __name__ == "__main__":
    unittest.main()
