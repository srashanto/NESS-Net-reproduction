"""Run the authors' inference and evaluation on all nine test benchmarks."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


BENCHMARKS = (
    "DUTLF-Depth", "LFSD", "NJU2K_Test", "NLPR_Test", "RGBD135",
    "ReDWeb-S", "SIP", "SSD", "STERE",
)


def inference_source(source):
    code = (source / "test.py").read_text(encoding="utf-8")
    replacements = {
        "os.environ['CUDA_VISIBLE_DEVICES'] = '1,2'": "",
        "import pydensecrf.densecrf as dcrf": "",
        "test_datasets = ['LFSD', 'NJU2K_Test']": f"test_datasets = {BENCHMARKS!r}",
        "for dataset in test_datasets:": "@torch.inference_mode()\ndef predict():",
    }
    for old, new in replacements.items():
        if code.count(old) != 1:
            raise ValueError(f"Unexpected upstream test.py near {old!r}")
        code = code.replace(old, new)
    prefix, body = code.split("def predict():\n", 1)
    code = prefix + "def predict():\n    for dataset in test_datasets:\n"
    code += "".join(f"    {line}" if line.strip() else line for line in body.splitlines(keepends=True))
    return code + "\n\npredict()\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("upstream"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--general-stage", action="store_true")
    options = parser.parse_args()
    source, data, checkpoint, output = (
        path.resolve() for path in (options.source, options.data_dir, options.checkpoint, options.output)
    )
    if not checkpoint.is_file():
        parser.error(f"Checkpoint file missing: {checkpoint}")
    gt = data / "test_data" / "gt"
    expected = {}
    for benchmark in BENCHMARKS:
        expected[benchmark] = {path.name for path in (gt / benchmark).glob("*.png")}
        if not expected[benchmark]:
            parser.error(f"Ground-truth PNGs missing for {benchmark}")

    predictions = output / "predictions"
    with TemporaryDirectory() as temp:
        script = Path(temp) / "predict.py"
        script.write_text(inference_source(source), encoding="utf-8")
        command = [
            sys.executable, "-u", str(script), "--data_dir", str(data),
            "--model_path", str(checkpoint), "--save_dir", str(predictions),
        ]
        if options.general_stage:
            command.append("--general_stage")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
        subprocess.run(command, cwd=source, env=env, check=True)

    for benchmark, labels in expected.items():
        generated = {path.name for path in (predictions / benchmark).glob("*.png")}
        if generated != labels:
            raise ValueError(
                f"{benchmark}: {len(labels - generated)} missing and "
                f"{len(generated - labels)} unexpected prediction files"
            )
    subprocess.run(
        [sys.executable, "-u", "main.py", "--datasets", *BENCHMARKS,
         "--gt_root_dir", str(gt), "--pred_root_dir", str(predictions),
         "--save_dir", str(output / "metrics")],
        cwd=source / "eval", check=True,
    )


if __name__ == "__main__":
    main()
