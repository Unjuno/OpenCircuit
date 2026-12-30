from run import report, Path

for name, s in zip(["results.csv", "summary.json"], report()):
    assert Path(name).read_text() == s
