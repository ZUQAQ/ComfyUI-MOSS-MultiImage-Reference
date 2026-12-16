import unittest

from test_features import _import

modes = _import("project_mode")
presets = _import("preset_io")


class SubjectModeTests(unittest.TestCase):
    def test_existing_character_is_the_only_group_read(self):
        role = presets.FeatureSource("角色", None, 1.0)
        hat = presets.FeatureSource("帽子", None, 1.0)
        cache = object()
        stored = presets.CharacterPreset(cache, (role, hat), {})
        subject, original = modes.subject_preset(stored)
        self.assertEqual(original, "角色")
        self.assertEqual(tuple(source.name for source in subject.sources), ("主体",))
        self.assertIs(subject.kv, cache)
        self.assertEqual(stored.sources, (role, hat))

    def test_explicit_subject_wins_and_ambiguous_presets_are_rejected(self):
        self.assertEqual(modes.subject_name(("主体", "角色", "帽子")), "主体")
        self.assertEqual(modes.subject_name(("Mira",)), "Mira")
        with self.assertRaisesRegex(ValueError, "没有明确的主体"):
            modes.subject_name(("脸", "头发"))

