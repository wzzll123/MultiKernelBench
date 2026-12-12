import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dataset import dataset
from prompt_generators.prompt_utils import ascendc_template, get_reference_path
from utils import ascend_compile_pipeline as pipeline
from utils.utils import underscore_to_pascalcase


class TestAscendNames(unittest.TestCase):
    def test_dataset(self):
        symbols = set()
        numbered = 0
        for task in dataset:
            numbered += task[0].isdigit()
            name = ("op_" if task[0].isdigit() else "") + task + "_custom"
            capital = underscore_to_pascalcase(name)
            prompt = ascendc_template("model", "source", "example", task, "10_relu")
            self.assertIn(f"kernel name `{name}` (PascalCase: `{capital}`)", prompt)
            self.assertIn("Original architecture with kernel name `op_10_relu_custom`", prompt)
            ref = Path(get_reference_path(task))
            self.assertEqual(ref.stem, task)
            self.assertTrue(ref.is_file())
            for symbol in (name, capital):
                self.assertRegex(symbol, r"^[A-Za-z_][A-Za-z_0-9]*$")
                self.assertNotIn(symbol, symbols)
                symbols.add(symbol)
        self.assertGreater(numbered, 0)
        subprocess.run(["clang++", "-x", "c++", "-fsyntax-only", "-"], check=True,
                       input="".join(f"void {s}();\n" for s in sorted(symbols)), text=True)
        print(len(dataset), "tasks,", numbered, "numbered,", len(symbols), "unique C++ declarations")

    def test_project(self):
        print("Project test uses mocked subprocesses for generation, build, deploy and pybind")
        for task, name, capital in [("10_relu", "op_10_relu_custom", "Op10ReluCustom"),
                                    ("add", "add_custom", "AddCustom")]:
            with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "op_engineer_dir", tmp), \
                    patch.dict(os.environ, LD_LIBRARY_PATH=""), patch.object(subprocess, "run") as run:
                root = Path(tmp)
                project = root / capital
                (root / "CppExtension/csrc").mkdir(parents=True)

                def fake_run(args, **kwargs):
                    if args[0] == "msopgen":
                        self.assertEqual(args[3], name + ".json")
                        self.assertEqual(args[-1], capital)
                        for folder in ("op_kernel", "op_host", "build_out"):
                            (project / folder).mkdir(parents=True)
                        (project / "build_out/custom_opp_test.run").touch()

                run.side_effect = fake_run
                context = dict(project_json_src=capital, host_tiling_src=name, host_operator_src=capital,
                               kernel_src=name, python_bind_src=name, model_src="pass")
                cwd = os.getcwd()
                try:
                    pipeline.ascend_compile("", task, context)
                finally:
                    os.chdir(cwd)
                self.assertEqual((root / f"{name}.json").read_text(), capital)
                self.assertEqual((project / f"op_host/{name}_tiling.h").read_text(), name)
                self.assertEqual((project / f"op_host/{name}.cpp").read_text(), capital)
                self.assertEqual((project / f"op_kernel/{name}.cpp").read_text(), name)
                self.assertEqual((root / "CppExtension/csrc/op.cpp").read_text(), name)
