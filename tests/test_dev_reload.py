from __future__ import annotations

import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path

from test_features import PROJECT, _import

dev_reload = _import("dev_reload")


class DevReloadTests(unittest.TestCase):
    def test_collect_dev_mtimes_scans_css_js_py(self):
        mtimes = dev_reload.collect_dev_mtimes()
        self.assertGreater(mtimes["css"], 0.0)
        self.assertGreater(mtimes["js"], 0.0)
        self.assertGreater(mtimes["py"], 0.0)
        self.assertEqual(mtimes["latest"], max(mtimes["css"], mtimes["js"], mtimes["py"]))

    def test_patch_node_class_updates_execute_in_place(self):
        class OldNode:
            VERSION = 1

            @classmethod
            def execute(cls, x):
                return x + 1

        class NewNode:
            VERSION = 2

            @classmethod
            def execute(cls, x):
                return x * 10

        self.assertTrue(dev_reload.patch_node_class(OldNode, NewNode))
        self.assertEqual(OldNode.VERSION, 2)
        self.assertEqual(OldNode.execute(5), 50)

    def test_reload_moss_modules_reloads_and_patches_registered_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "fake_hot_pkg"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            mod_path = pkg_dir / "project_mode.py"
            mod_path.write_text(
                "class DemoNode:\n    @classmethod\n    def execute(cls):\n        return 'v1'\n",
                encoding="utf-8",
            )
            sys.path.insert(0, tmp)
            try:
                pkg = importlib.import_module("fake_hot_pkg")
                sub = importlib.import_module("fake_hot_pkg.project_mode")
                old_cls = sub.DemoNode
                mapping = {"DemoNode": old_cls}
                self.assertEqual(old_cls.execute(), "v1")

                mod_path.write_text(
                    "class DemoNode:\n    @classmethod\n    def execute(cls):\n        return 'v2'\n",
                    encoding="utf-8",
                )
                importlib.invalidate_caches()
                result = dev_reload.reload_moss_modules(
                    package_name=pkg.__name__, node_mappings=mapping
                )
                self.assertTrue(result["ok"], msg=result)
                self.assertIn("project_mode", result["reloaded"])
                self.assertIn("DemoNode", result["patched_nodes"])
                # Original class identity preserved while execute() now runs v2
                self.assertIs(mapping["DemoNode"], old_cls)
                self.assertEqual(old_cls.execute(), "v2")
            finally:
                sys.path.remove(tmp)
                sys.modules.pop("fake_hot_pkg.project_mode", None)
                sys.modules.pop("fake_hot_pkg", None)

    def test_reload_real_plugin_modules_clean(self):
        res = dev_reload.reload_moss_modules(package_name=PROJECT.__name__)
        self.assertTrue(res["ok"], msg=res.get("errors"))
        self.assertGreater(len(res["reloaded"]), 0)


if __name__ == "__main__":
    unittest.main()
