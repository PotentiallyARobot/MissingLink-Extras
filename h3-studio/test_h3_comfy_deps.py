"""Simulate Colab's import order without downloading wheels or loading Torch."""
from importlib.machinery import PathFinder
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from h3_comfy_deps import ensure_comfy_extensions


def wheel(root, name, version):
    module = name.replace("-", "_")
    info = root / f"{module}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
    package = root / module
    package.mkdir()
    (package / "__init__.py").touch()
    return package


class ComfyExtensionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.snapshot = self.root / "snapshot"
        self.colab = self.root / "colab"
        self.req = self.root / "requirements.txt"
        self.req.write_text("torch\ncomfy-kitchen==0.2.44\ncomfy-aimdo == 0.6.2 # pinned\n")
        wheel(self.snapshot, "comfy-kitchen", "0.2.35")
        wheel(self.snapshot, "comfy-aimdo", "0.5.5")
        wheel(self.snapshot, "torch", "2.11.0+cu130")
        wheel(self.colab, "comfy-kitchen", "0.2.44")
        wheel(self.colab, "comfy-aimdo", "0.6.2")
        self.paths = [str(self.snapshot), str(self.colab)]

    @staticmethod
    def install(command, check):
        target = Path(command[command.index("--target") + 1])
        for spec in command[command.index("--target") + 2:]:
            wheel(target, *spec.split("=="))

    def test_snapshot_repair_and_cached_relaunch(self):
        with patch("subprocess.run", side_effect=self.install) as pip:
            for _ in range(2):
                with patch.object(sys, "path", self.paths.copy()):
                    ensure_comfy_extensions(self.root, self.cache)
                    for module in ("comfy_kitchen", "comfy_aimdo", "torch"):
                        origin = Path(PathFinder.find_spec(module).origin)
                        expected = self.snapshot if module == "torch" else self.cache
                        self.assertTrue(origin.is_relative_to(expected))
            pip.assert_called_once()
            command = pip.call_args.args[0]
            self.assertIn("--no-deps", command)
            self.assertIn("--only-binary=:all:", command)
            self.assertEqual(command[command.index("--target") + 2:],
                             ["comfy-aimdo==0.6.2", "comfy-kitchen==0.2.44"])
            self.assertTrue(pip.call_args.kwargs["check"])

    def test_audio_nodes_get_the_snapshot_pydantic_core(self):
        wheel(self.snapshot, "pydantic", "2.13.5")
        info = self.snapshot / "pydantic-2.13.5.dist-info" / "METADATA"
        with info.open("a") as stream:
            stream.write("Requires-Dist: pydantic-core==2.46.5\nRequires-Dist: typing-extensions>=4.14.1\n")
        wheel(self.colab, "pydantic-core", "2.50.5")
        self.req.write_text("pydantic~=2.0\n")
        with patch.object(sys, "path", self.paths.copy()), patch("subprocess.run", side_effect=self.install) as pip:
            ensure_comfy_extensions(self.root, self.cache)
            command = pip.call_args.args[0]
            self.assertEqual(command[command.index("--target") + 2:], ["pydantic-core==2.46.5"])
            self.assertTrue(Path(PathFinder.find_spec("pydantic_core").origin).is_relative_to(self.cache))

    def test_matching_or_older_comfy_needs_no_install(self):
        with patch("subprocess.run") as pip, patch.object(sys, "path", [str(self.colab)]):
            ensure_comfy_extensions(self.root, self.cache)
            self.req.write_text("torch\ncomfy-kitchen\n")
            ensure_comfy_extensions(self.root, self.cache)
            self.req.unlink()
            ensure_comfy_extensions(self.root, self.cache)
            pip.assert_not_called()
            self.assertEqual(sys.path, [str(self.colab)])

    def test_failed_install_does_not_activate_incomplete_directory(self):
        with patch.object(sys, "path", self.paths.copy()):
            with patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "pip")):
                with self.assertRaises(subprocess.CalledProcessError):
                    ensure_comfy_extensions(self.root, self.cache)
            self.assertEqual(sys.path, self.paths)
            with patch("subprocess.run", side_effect=self.install):
                ensure_comfy_extensions(self.root, self.cache)
            self.assertIn(str(self.cache), sys.path[0])


if __name__ == "__main__":
    unittest.main()
