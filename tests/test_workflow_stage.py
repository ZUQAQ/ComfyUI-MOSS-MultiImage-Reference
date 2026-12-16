import unittest

from test_features import _import

stage = _import("workflow_stage")


class WorkflowStageTests(unittest.TestCase):
    def test_save_only_requests_reference_even_if_scope_is_linked(self):
        self.assertEqual(
            stage.requested_stage_inputs(new_preset=True, saving=True, temporary=True,
                                         reference=None, feature_scope=None),
            ["reference"],
        )

    def test_existing_preset_generation_does_not_fetch_reference_cards(self):
        self.assertEqual(
            stage.requested_stage_inputs(new_preset=False, saving=False, temporary=False,
                                         reference=None, feature_scope=None),
            ["feature_scope"],
        )

    def test_temporary_reference_is_an_explicit_generation_option(self):
        self.assertEqual(
            stage.requested_stage_inputs(new_preset=False, saving=False, temporary=True,
                                         reference=None, feature_scope=None),
            ["feature_scope", "reference"],
        )

    def test_unsaved_preset_requires_explicit_save(self):
        self.assertEqual(
            stage.requested_stage_inputs(new_preset=True, saving=False, temporary=False,
                                         reference=None, feature_scope=None),
            [],
        )
        with self.assertRaisesRegex(ValueError, "提取并保存预设"):
            stage.require_saved_preset(new_preset=True, saving=False)
        stage.require_saved_preset(new_preset=True, saving=True)
        stage.require_saved_preset(new_preset=False, saving=False)

    def test_disconnected_or_resolved_inputs_are_not_requested(self):
        self.assertEqual(
            stage.requested_stage_inputs(new_preset=False, saving=False, temporary=True, reference={}),
            [],
        )
