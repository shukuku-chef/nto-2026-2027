"""Run the same private structured-reader experiment on a Colab GPU."""
import argparse
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def valid(path, info):
    return path.is_file() and path.stat().st_size == info["bytes"] and digest(path) == info["sha256"]


def fetch(entry, directory):
    target = directory / Path(entry["path"]).name
    if valid(target, entry):
        return target
    tmp = target.with_suffix(".partial")
    try:
        with urlopen(entry["url"], timeout=180) as source, tmp.open("wb") as stream:
            while chunk := source.read(4 << 20):
                stream.write(chunk)
    except (OSError, URLError):
        raise RuntimeError(f"Transfer failed for {target.name}") from None
    if not valid(tmp, entry):
        raise ValueError(f"Corrupt artifact {target.name}")
    tmp.replace(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("corpus", type=Path, nargs="?")
    parser.add_argument("weights", type=Path, nargs="?")
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/content/nto-structured"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--supervision-only", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    parser.add_argument("--packed-training", action="store_true")
    parser.add_argument("--fold-dir", type=Path)
    parser.add_argument("--context-budget",type=int,choices=(32,64),default=32)
    parser.add_argument("--official-test",action="store_true")
    parser.add_argument("--prediction-variant",choices=("direct","checked","proof-preferred","windowed","numeric-consensus"),default="proof-preferred")
    parser.add_argument("--windows",type=int,choices=(1,2),default=1)
    parser.add_argument("--extended-ops",action="store_true")
    parser.add_argument("--proof-targets",action="store_true")
    parser.add_argument("--operand-pointers",action="store_true")
    parser.add_argument("--narrow-numeric",action="store_true")
    parser.add_argument("--grouped-numeric",action="store_true")
    parser.add_argument("--synthetic-distractors",action="store_true")
    parser.add_argument("--calendar-role-examples",action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    inputs = root / "input"
    inputs.mkdir(parents=True, exist_ok=True)

    for name in ("data/corpus.parquet", "qwen-nf4/model.safetensors"):
        if (inputs / name).is_symlink():
            (inputs / name).unlink()
    with zipfile.ZipFile(args.bundle) as bundle:
        needed = json.loads(bundle.read("external.json"))
        if args.supervision_only or args.preflight:
            del needed["qwen-nf4/model.safetensors"]
        sources = {"data/corpus.parquet": args.corpus, "qwen-nf4/model.safetensors": args.weights}
        sources = {name: sources[name] for name in needed}
        if args.transfer:
            entries = [item for item in json.loads(args.transfer.read_text()) if item["path"] in needed]
            if {item["path"]: {k: item[k] for k in ("bytes", "sha256")} for item in entries} != needed:
                raise ValueError("Transfer manifest differs from the frozen bundle")
            directory = root / "assets"
            directory.mkdir(exist_ok=True)
            sources = {item["path"]: fetch(item, directory) for item in entries}
        else:
            for name, info in needed.items():
                if sources[name] is None or not valid(sources[name], info):
                    raise ValueError(f"Missing file or hash mismatch for {name}")
        for item in bundle.infolist():
            if item.filename != "external.json":
                if not (inputs / item.filename).resolve().is_relative_to(inputs):
                    raise ValueError("Bundle entry is outside the input directory")
                bundle.extract(item, inputs)

    for target, path in sources.items():
        local = inputs / target
        if local.exists():
            raise FileExistsError(local)
        local.symlink_to(path.resolve())
    spec = importlib.util.spec_from_file_location("structured_experiment", inputs / "run.py")
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    experiment.INPUT = inputs
    fit_contexts = inputs / "train-context-ranks.json" if args.packed_training else None
    experiment.OUT = root / ("packed-results" if args.packed_training else "results")
    held_path = None
    if args.fold_dir is not None:
        fit_contexts = args.fold_dir/"train-context-ranks.json"
        held_path = args.fold_dir/"held-questions.csv"
        experiment.OUT = root/f"results-{args.fold_dir.name}"
    if args.context_budget==64:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-64")
    if args.extended_ops:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-extended-ops")
    if args.proof_targets:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-proof-targets")
    if args.operand_pointers:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-operand-pointers")
    if args.narrow_numeric:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-narrow-numeric")
    if args.grouped_numeric:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-grouped")
    if args.synthetic_distractors:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-distractors")
    if args.calendar_role_examples:
        experiment.OUT = experiment.OUT.with_name(experiment.OUT.name+"-calendar-roles")
    if args.supervision_only:
        default = args.fold_dir is None and args.context_budget==32 and not (args.extended_ops or args.proof_targets or args.operand_pointers)
        destination = root/"supervision" if default else experiment.OUT/"supervision"
        experiment.build_supervision(destination,fit_contexts=fit_contexts,held_path=held_path,
                                     context_budget=args.context_budget,official_test=args.official_test,
                                     extended_ops=args.extended_ops,proof_targets=args.proof_targets or args.operand_pointers,
                                     operand_pointers=args.operand_pointers,narrow_numeric=args.narrow_numeric,
                                     synthetic_distractors=args.synthetic_distractors,
                                     calendar_role_examples=args.calendar_role_examples)
    else:
        experiment.run(fit_contexts=fit_contexts,preflight=args.preflight,fold_dir=args.fold_dir,
                       context_budget=args.context_budget,official_test=args.official_test,
                       prediction_variant=args.prediction_variant,windows=args.windows,extended_ops=args.extended_ops,
                       proof_targets=args.proof_targets,operand_pointers=args.operand_pointers,narrow_numeric=args.narrow_numeric,
                       grouped_numeric=args.grouped_numeric,synthetic_distractors=args.synthetic_distractors,
                       calendar_role_examples=args.calendar_role_examples)


if __name__ == "__main__":
    main()
