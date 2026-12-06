"""Package the structured reader and its local dependencies as one cloud script."""

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
MAIN_CALL = """run(args.allow_supervision_variant,args.fit_contexts,args.preflight,args.fold_dir,args.context_budget,
        args.official_test,args.prediction_variant,args.windows,args.extended_ops,args.proof_targets,args.operand_pointers,
        args.narrow_numeric,args.grouped_numeric,args.synthetic_distractors,args.calendar_role_examples)"""


def module_prefix(name,end_marker,local_imports=()):
    source=(HERE/name).read_text()
    before,end,after=source.partition(end_marker)
    if not end:
        raise ValueError(f"{name} lacks the packaging boundary {end_marker!r}")
    return "\n".join(line for line in before.splitlines() if not line.startswith(local_imports))


def cloud_source(profile, proof_windows=False):
    if profile == "frozen-teacher":
        runtime = module_prefix("calendar_slots.py", "\ndef choose(")
        reader = module_prefix("isolated_structured_reader.py", "\ndef run(", ("from calendar_slots import",))
        lookup = module_prefix("train_structured_reader.py", "\ndef check_supervision(").split("\ndef file_hash(",1)[1]
        main = (HERE/"expanded_frozen_teacher.py").read_text()
        imports = ("from calendar_slots import", "from isolated_structured_reader import", "from train_structured_reader import")
        main = "\n".join(line for line in main.splitlines() if not line.startswith(imports))
        result = "\n\n".join((runtime, reader, "def file_hash("+lookup, main))+"\n"
        compile(result,"<expanded-frozen-teacher-cloud>","exec")
        return result
    vote=module_prefix("isolated_reader_vote.py","\ndef run(")
    reader=module_prefix("isolated_structured_reader.py","\ndef infer(",("from calendar_slots import",))
    builder=module_prefix("build_structured_supervision.py",'\nif __name__=="__main__":',
                          ("from isolated_reader_vote import","from isolated_structured_reader import"))
    trainer=(HERE/"train_structured_reader.py").read_text()
    local=("from build_structured_supervision import","from isolated_reader_vote import","from isolated_structured_reader import")
    trainer="\n".join(line for line in trainer.splitlines() if not line.startswith(local))
    if trainer.count(MAIN_CALL)!=1:
        raise ValueError("The structured reader CLI changed; update the cloud entry point")
    if profile=="packed":
        entry=MAIN_CALL.replace("args.fit_contexts","args.fit_contexts or next(INPUT.rglob(\"train-context-ranks.json\"))")
    elif profile.startswith("fold-") or profile=="official-test":
        test=profile=="official-test"
        entry=f'''run(preflight=args.preflight,fold_dir=cloud_fold({profile!r}),context_budget=64,official_test={test!r},
        prediction_variant=args.prediction_variant,windows=args.windows,extended_ops=args.extended_ops,
        proof_targets=args.proof_targets,operand_pointers=args.operand_pointers,narrow_numeric=args.narrow_numeric,
        grouped_numeric=args.grouped_numeric,synthetic_distractors=args.synthetic_distractors,
        calendar_role_examples=args.calendar_role_examples)'''
    else:
        entry=MAIN_CALL
    if proof_windows:
        parse_args="    args = parser.parse_args()"
        if trainer.count(parse_args)!=1:
            raise ValueError("The structured reader CLI changed; update the launch defaults")
        trainer=trainer.replace(parse_args,
            "    parser.set_defaults(windows=2, extended_ops=True, proof_targets=True)\n"+parse_args)
    result="\n\n".join((vote,reader,builder,trainer.replace(MAIN_CALL,entry)))+"\n"
    compile(result,"<structured-reader-cloud>","exec")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--profile",choices=("standard","packed","fold-0","fold-1","fold-2","fold-3","official-test","frozen-teacher"),
                        default="standard")
    parser.add_argument("--proof-windows",action="store_true",help="Default to two windows and proof supervision")
    args=parser.parse_args()
    args.output.write_text(cloud_source(args.profile,args.proof_windows))
