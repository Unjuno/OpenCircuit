from evaluate import report
from pathlib import Path
import time, json, resource

start = time.monotonic()
report()
Path("environment.json").write_text(
    json.dumps(
        dict(
            seconds=time.monotonic() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            updated=0,
            neural_forwards=0,
        ),
        indent=2,
    )
)
