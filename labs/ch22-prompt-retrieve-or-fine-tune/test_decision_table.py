"""Light, deterministic checks for Chapter 22. Run: python -m unittest discover -s . -p 'test_*.py'."""
import unittest
from dataclasses import replace
from decision_table import TASKS, decide


class Decisions(unittest.TestCase):
    def test_code_before_weights(self):
        t = replace(TASKS[0], step_is_computable=True)
        self.assertEqual(decide(t)[0], "code")

    def test_outside_facts_before_accuracy(self):
        t = replace(TASKS[0], facts_outside_input=True, prompted_score=1.0)
        self.assertEqual(decide(t)[0], "retrieve")

    def test_prompt_has_to_meet_time_too(self):
        self.assertEqual(decide(TASKS[0])[0], "fine-tune")
        self.assertEqual(decide(replace(TASKS[0], prompted_p50_s=2))[0], "prompt")

    def test_no_data_does_not_become_finetune(self):
        self.assertEqual(decide(replace(TASKS[0], labelled_examples=0))[0], "prompt, then collect data")


if __name__ == "__main__":
    unittest.main()
