"""関数の引数から、コマンドラインの引数を作る小さな道具 (例: def main(n_serial: int = 1500) → --n-serial 1500)。
エントリポイントが複数あるときは、最初の引数で関数を選ぶ (例: python bridge_sft.py bridge_main --name bx1)。"""
import argparse
import inspect
import sys


def run(*funcs):
    argv = sys.argv[1:]
    f = funcs[0]
    if len(funcs) > 1 and argv and not argv[0].startswith("-"):
        f = {g.__name__: g for g in funcs}[argv[0]]
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog=f.__name__)
    for name, p in inspect.signature(f).parameters.items():
        opt = "--" + name.replace("_", "-")
        if p.default is inspect.Parameter.empty:
            ap.add_argument(opt, dest=name, required=True)
        elif isinstance(p.default, bool):
            ap.add_argument(opt, dest=name, action="store_true", default=p.default)
        else:
            ap.add_argument(opt, dest=name, type=type(p.default), default=p.default)
    return f(**vars(ap.parse_args(argv)))
