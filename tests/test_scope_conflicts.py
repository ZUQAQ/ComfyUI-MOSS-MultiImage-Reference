import unittest

from test_features import _import

conflicts = _import("scope_conflicts")
annotations = _import("feature_annotations")


class ScopeConflictTests(unittest.TestCase):
    def test_restores_only_muted_enabled_scope_layers(self):
        source_mask = object()
        controls = (
            annotations.Control("角色", 0.0, None),
            annotations.Control("帽子", 0.0, None),
            annotations.Control("服装", 1.0, None),
        )
        manual = {"角色": 0, "帽子": 0, "服装": 1.0}
        restored_manual, restored_controls, names = conflicts.restore_muted_scope_features(
            ["帽子"], manual, controls)

        self.assertEqual(names, ("帽子",))
        self.assertEqual(restored_manual, {"角色": 0, "帽子": 1.0, "服装": 1.0})
        self.assertEqual([control.strength for control in restored_controls], [0.0, 1.0, 1.0])
        self.assertEqual(manual, {"角色": 0, "帽子": 0, "服装": 1.0})

    def test_keeps_existing_scope_control_strength_and_mask(self):
        mask = object()
        controls = (annotations.Control("帽子", 1.4, mask),)
        restored_manual, restored_controls, names = conflicts.restore_muted_scope_features(
            ["帽子"], {"帽子": 0}, controls)

        self.assertEqual(names, ("帽子",))
        self.assertEqual(restored_manual["帽子"], 1.0)
        self.assertEqual(restored_controls[0].strength, 1.4)
        self.assertIs(restored_controls[0].mask, mask)

    def test_no_scope_request_leaves_data_unchanged(self):
        controls = (annotations.Control("帽子", 0.0, None),)
        manual = {"帽子": 0}
        restored_manual, restored_controls, names = conflicts.restore_muted_scope_features(
            [], manual, controls)
        self.assertEqual(restored_manual, manual)
        self.assertEqual(restored_controls, controls)
        self.assertEqual(names, ())

    def test_scope_notice_names_repaired_features(self):
        self.assertEqual(conflicts.scope_repair_message(()), "")
        self.assertIn("帽子", conflicts.scope_repair_message(("帽子",)))
