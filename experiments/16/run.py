import csv, json, time, statistics
from itertools import combinations
from pathlib import Path


def compare(rows, phase, book):
    sets = [
        {i for i, row in enumerate(rows) if row[j] == "1"} for j in range(len(rows[0]))
    ]
    native = set.union(*sets[:3])
    proposed = sets[3:7] if phase == 15 else sets[3::3]
    controls = sets[7:] if phase == 15 else sets[4::3] + sets[5::3]
    eligible = set.union(*proposed) - native
    subsets = [set.union(*s) - native for s in combinations(controls, 4)]
    n = len(eligible)
    counts = list(map(len, subsets))
    return dict(
        phase=phase,
        book=book,
        proposed=n,
        subsets=len(counts),
        win=sum(n > c for c in counts),
        tie=counts.count(n),
        loss=sum(n < c for c in counts),
        control_min=min(counts),
        control_median=statistics.median(counts),
        control_max=max(counts),
        avg_unmatched=statistics.mean(len(eligible - s) for s in subsets),
    )


def main():
    start = time.monotonic()
    results = []
    for phase, books in [(13, [1661, 98]), (14, [74, 174]), (15, [35, 219])]:
        with open(f"../{phase}/audit.csv") as f:
            rows = list(csv.reader(f))[1:]
        assert len(rows) == 1024
        for i, book in enumerate(books):
            r = compare(rows[i * 512 : (i + 1) * 512], phase, book)
            assert (
                r["proposed"]
                == json.load(open(f"../{phase}/summary.json"))[str(book)]["exclusive"]
            )
            results.append(r)
    with open("results.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    passes = [
        phase
        for phase in (13, 14, 15)
        if all(2 * r["win"] > r["subsets"] for r in results if r["phase"] == phase)
    ]
    Path("summary.json").write_text(
        json.dumps(dict(passes=passes, seconds=time.monotonic() - start), indent=2)
    )


if __name__ == "__main__":
    main()
