"""Offline tests: no network, no MuJoCo. Run with `python -m unittest discover tests`."""
import base64
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_steps.env import CameraImage, ToyEnv
from adaptive_steps.loop import failure_record, run_attempt, run_closed_loop
from adaptive_steps.primitives import DEFAULT_STEP_SIZES, StepSizes, build_primitives, menu
from adaptive_steps.records import ReviserError, Revision, SelectorError
from adaptive_steps.reviser import AstraReviser, RuleReviser, parse_revision
from adaptive_steps.selector import JevSelector, ScriptedSelector

PNG = b"\x89PNG\r\n\x1a\n" + b"fake"


class Primitives(unittest.TestCase):
    def test_twenty_one_options_with_given_sizes(self):
        options = build_primitives([0.4, 0.0, 0.2], StepSizes(25, 6, 1))
        self.assertEqual(len(options), 21)
        self.assertEqual(len({o.id for o in options}), 21)
        by_id = {o.id: o for o in options}
        self.assertAlmostEqual(by_id["x_pos_coarse"].target[0], 0.425)
        self.assertAlmostEqual(by_id["z_neg_fine"].target[2], 0.199)
        self.assertEqual(by_id["close"].gripper, "close")

    def test_out_of_workspace_move_is_rejected_not_clipped(self):
        options = {o.id: o for o in build_primitives([0.64, 0.0, 0.2], DEFAULT_STEP_SIZES)}
        self.assertFalse(options["x_pos_coarse"].admitted)
        self.assertAlmostEqual(options["x_pos_coarse"].target[0], 0.68)
        self.assertNotIn("x_pos_coarse", menu(options.values()))
        self.assertIn("x_pos_fine", menu(options.values()))

    def test_step_size_constraints(self):
        for bad in [(10, 10, 2), (2, 10, 40), (70, 10, 2), (40, 10, 0.1), (40, 10, float("nan"))]:
            with self.assertRaises(ValueError):
                StepSizes(*bad)


class ClosedLoop(unittest.TestCase):
    def test_fixed_sizes_fail_then_revision_succeeds(self):
        result = run_closed_loop(ToyEnv(), ScriptedSelector(), RuleReviser(), max_attempts=4, max_steps=80)
        self.assertTrue(result.success)
        self.assertEqual([a.failure_reason for a in result.attempts], ["stalled", None])
        self.assertEqual(result.attempts[1].step_sizes, StepSizes(40, 10, 1))
        self.assertEqual(len(result.revisions), 1)

    def test_baseline_without_reviser_runs_one_attempt(self):
        result = run_closed_loop(ToyEnv(), ScriptedSelector(), None, max_attempts=4)
        self.assertFalse(result.success)
        self.assertEqual((len(result.attempts), result.stop_reason), (1, "no_reviser"))

    def test_stops_after_max_attempts(self):
        class Useless:
            calls = 0
            def revise(self, failure):
                self.calls += 1
                return Revision(StepSizes(40, 10 + self.calls, 2))
        reviser = Useless()
        result = run_closed_loop(ToyEnv(), ScriptedSelector(), reviser, max_attempts=3)
        self.assertFalse(result.success)
        self.assertEqual((len(result.attempts), reviser.calls, result.stop_reason), (3, 2, "max_attempts"))

    def test_stops_on_unchanged_sizes_and_on_reviser_error(self):
        class Same:
            def revise(self, failure):
                return Revision(failure.step_sizes)
        class Broken:
            def revise(self, failure):
                raise ReviserError("bad")
        self.assertEqual(run_closed_loop(ToyEnv(), ScriptedSelector(), Same()).stop_reason, "unchanged_step_sizes")
        result = run_closed_loop(ToyEnv(), ScriptedSelector(), Broken())
        self.assertEqual((result.stop_reason, len(result.attempts)), ("reviser_error", 1))

    def test_step_budget_and_selector_error_are_failures(self):
        self.assertEqual(run_attempt(ToyEnv(), ScriptedSelector(), DEFAULT_STEP_SIZES, max_steps=5).failure_reason,
                         "step_budget_exhausted")
        class Down:
            def select(self, *args):
                raise SelectorError("down")
        self.assertEqual(run_attempt(ToyEnv(), Down(), DEFAULT_STEP_SIZES).failure_reason, "selector_error")


class JevRequest(unittest.TestCase):
    def test_images_become_referenced_assets(self):
        seen = {}
        def post(url, *, headers, payload, timeout):
            seen.update(url=url, headers=headers, payload=payload)
            return {"model": "jev-x", "answers": {"action": {"type": "choice", "choice": "hold",
                    "confidence": 0.7, "probabilities": {"hold": 0.8, "open": 0.2}}},
                    "usage": {"input_tokens": 100, "output_tokens": 1}}
        selector = JevSelector(api_key="k", post=post)
        decision = selector.select({"observation": {"tcp": [0, 0, 0]}}, {"hold": "Hold.", "open": "Open."},
                                   [CameraImage("external", PNG), CameraImage("wrist", PNG)])
        self.assertEqual((decision.choice, decision.confidence), ("hold", 0.7))
        payload = seen["payload"]
        self.assertEqual(seen["headers"]["TypeSafe-Danger-Zone-Images"], "true")
        self.assertEqual(set(payload["state"]["cameras"]), {"external", "wrist"})
        self.assertEqual(set(payload["state"]["cameras"].values()), set(payload["assets"]))
        asset = next(iter(payload["assets"].values()))
        self.assertEqual((asset["format"], base64.b64decode(asset["data_base64"])), ("png", PNG))
        self.assertEqual(payload["questions"]["action"]["type"], "choice")

    def test_no_images_means_no_assets_and_no_header(self):
        def post(url, *, headers, payload, timeout):
            self.assertNotIn("assets", payload)
            self.assertNotIn("TypeSafe-Danger-Zone-Images", headers)
            return {"answers": {"action": {"choice": "hold"}}}
        JevSelector(api_key="k", post=post).select({}, {"hold": "Hold."})

    def test_unoffered_choice_is_an_error(self):
        post = lambda url, **kw: {"answers": {"action": {"choice": "jump"}}}
        with self.assertRaises(SelectorError):
            JevSelector(api_key="k", post=post).select({}, {"hold": "Hold."})


class AstraRequest(unittest.TestCase):
    def failure(self):
        attempt = run_attempt(ToyEnv(), ScriptedSelector(), DEFAULT_STEP_SIZES)
        attempt.before_images = [CameraImage("external", PNG)]
        attempt.after_images = [CameraImage("external", PNG)]
        return failure_record(attempt, 80, [])

    def test_request_carries_record_and_images_and_parses_answer(self):
        seen = {}
        def post(url, *, headers, payload, timeout):
            seen.update(url=url, payload=payload)
            return {"choices": [{"message": {"content": json.dumps(
                {"diagnosis": "fine step too large", "step_sizes_mm": {"coarse": 30, "medium": 8, "fine": 1}})}}]}
        revision = AstraReviser(api_key="k", base_url="https://example.test/v1", post=post).revise(self.failure())
        self.assertEqual(revision.step_sizes, StepSizes(30, 8, 1))
        self.assertEqual(seen["url"], "https://example.test/v1/chat/completions")
        content = seen["payload"]["messages"][1]["content"]
        record = json.loads(content[0]["text"])
        self.assertEqual((record["failure_reason"], record["current_step_sizes_mm"]["fine"]), ("stalled", 2.0))
        self.assertEqual(sum(part["type"] == "image_url" for part in content), 2)

    def test_invalid_proposals_are_rejected(self):
        for bad in [None, {}, {"step_sizes_mm": {"coarse": 40, "medium": 10}},
                    {"step_sizes_mm": {"coarse": 500, "medium": 10, "fine": 2}},
                    {"step_sizes_mm": {"coarse": 10, "medium": 10, "fine": 2}},
                    {"step_sizes_mm": {"coarse": "40", "medium": 10, "fine": 2}}]:
            with self.assertRaises(ReviserError):
                parse_revision(bad)


if __name__ == "__main__":
    unittest.main()


def test_chat_selector_request_and_answer():
    from adaptive_steps.env import CameraImage
    from adaptive_steps.selector import ChatSelector
    seen = {}

    def post(url, *, headers, payload, timeout):
        seen.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": '{"choice": "close"}'}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3}}

    selector = ChatSelector(api_key="synthetic", model="test-model", base_url="https://chat.invalid/v1", post=post)
    decision = selector.select({"observation": {"tcp": [0, 0, 0]}}, {"close": "Close the gripper.", "hold": "Hold."},
                               [CameraImage("external", b"png-bytes")])
    assert decision.choice == "close" and decision.probabilities == {}
    assert seen["url"] == "https://chat.invalid/v1/chat/completions"
    assert seen["payload"]["model"] == "test-model" and "reasoning_effort" not in seen["payload"]
    assert [part["type"] for part in seen["payload"]["messages"][1]["content"]] == ["text", "text", "image_url"]
    assert (selector.calls, selector.input_tokens, selector.output_tokens) == (1, 11, 3)


def test_chat_selector_rejects_an_option_that_was_not_offered():
    import pytest
    from adaptive_steps.records import SelectorError
    from adaptive_steps.selector import ChatSelector

    def post(url, *, headers, payload, timeout):
        return {"choices": [{"message": {"content": '{"choice": "fly"}'}}]}

    with pytest.raises(SelectorError):
        ChatSelector(api_key="synthetic", post=post).select({}, {"hold": "Hold."})
