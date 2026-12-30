import runpy
from fit import fit, json, Path

if __name__ == "__main__":
    m = json.loads(Path("choice.json").read_text())
    assert m == fit()
    old = json.loads(Path("../136/choice.json").read_text())[0]
    tools = runpy.run_path("../139/evaluate.py")
    tools["write"](tools["report"](m, old))
