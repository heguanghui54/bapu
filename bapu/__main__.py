from pathlib import Path
import sys

if len(sys.argv) == 3 and sys.argv[1] == "--bapu-job":
    from bapu.jobs import run_job

    raise SystemExit(run_job(Path(sys.argv[2])))

from bapu.app import main

raise SystemExit(main())
