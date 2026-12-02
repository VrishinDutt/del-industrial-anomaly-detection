# DEL source migration candidate

Uninitialized local source tree. No repository was created, no commit history changed and no remote configured. Bounded discovery found no existing DEL Git repository. Historical implementations are preserved byte-identically in research/ and their complete frozen evidence is in the adjacent active Research tree. This source-only candidate deliberately excludes large datasets, joblib models, private faculty/student documents and deployment artifacts.

Layout: research/run_pilot.py is original pilot; research/linux_development is the original Linux extension; research/development/src is Mac v2; research/gain is gain audit; research/holdout is held-out code. These historical entrypoints have different relative-path expectations and are archival source, not a newly interchangeable CLI. Source provenance is mapped in ../Release_Control/inventory/COPY_PROVENANCE.csv and the authority register. Use the complete active Research snapshot for continuation, with registered data roots and a new isolated run directory.

Default safe operation: `python3 verify_saved.py` verifies the small evidence copied here without inference. Model fitting/fetching wrappers remain explicit historical commands and are not called by verification. `requirements-audit.txt` records the inspected numerical stack; original environment locks remain alongside active Research.

Before any future Git initialization/public release: review LICENSE and third-party terms, run the hygiene check, audit every intended staged file and outgoing history, confirm privacy and dataset redistribution rules. Git initialization, commit, push, repository creation and deployment are separate future actions, not performed by this package.
