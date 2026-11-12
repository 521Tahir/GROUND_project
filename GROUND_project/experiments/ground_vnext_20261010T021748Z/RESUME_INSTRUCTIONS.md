# RESUME
1. Read RESEARCH_STATE.json and EXPERIMENT_LEDGER.csv in /home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z.
2. Queue state: source /home/tahirahmad/GROUND_project/scripts/env.sh; ls $GROUND_QUEUE/running $GROUND_QUEUE/pending (daemon = pid whose fd/1 is queue_daemon4.log).
3. Submit jobs only via /home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z/code/GROUND_project/scripts/vnext/submit.sh (provenance manifest, proctitle Tahir_Code).
4. Never touch /home/tahirahmad/GROUND_Code-Cursor experiments or its processes; consume its results read-only.
5. Rebuild dashboards: python scripts/build_registry.py; python scripts/gap_dashboard.py (in /home/tahirahmad/GROUND_project/experiments/ground_vnext_20261010T021748Z).
