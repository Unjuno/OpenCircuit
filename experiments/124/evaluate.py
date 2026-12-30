from run import report, Path

for f, s in report().items():
    assert Path(f).read_text() == s
    print(s)
