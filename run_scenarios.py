"""Run everything:  python run_scenarios.py   -> prints all runs, a PASS/FAIL table, saves outputs/."""
import contextlib
import io
import sys

from config import OUTPUT_DIR
from graph import build_graph, save_graph_diagram
from scenarios import run_all
from tools import ALL_TOOLS


def main() -> int:
    buf = io.StringIO()

    class Tee:
        def write(self, s): sys.__stdout__.write(s); buf.write(s)
        def flush(self): sys.__stdout__.flush()

    with contextlib.redirect_stdout(Tee()):
        print(f"Tools loaded: {len(ALL_TOOLS)} -> {[t.name for t in ALL_TOOLS]}\n")
        method = save_graph_diagram(build_graph(), OUTPUT_DIR / "graph_diagram.png")
        print(f"Graph diagram saved to outputs/graph_diagram.png (drawn with: {method})\n")
        checks = run_all()
        print("\n" + "=" * 78 + "\nCHECK SUMMARY")
        for label, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        failed = [c for c in checks if not c[1]]
        print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed.")
    (OUTPUT_DIR / "scenario_results.txt").write_text(buf.getvalue(), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
