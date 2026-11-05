"""Run a shell command on the alpha DGX (spark-80ca) over SSH with the password from the ALPHA_PW env var
(passed inline per command, never written to disk). Usage: ALPHA_PW=... .venv/bin/python alpha.py 'nvidia-smi'"""
import os
import sys

import paramiko

host, user = os.environ.get("ALPHA_HOST", ""), os.environ.get("ALPHA_USER", "")
pw = os.environ.get("ALPHA_PW")
if not pw:
    sys.exit("ALPHA_PW not set")
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(host, username=user, password=pw, timeout=15, look_for_keys=False, allow_agent=False)
_, out, err = c.exec_command(sys.argv[1], timeout=int(os.environ.get("ALPHA_TIMEOUT", "120")))
print(out.read().decode(errors="replace"), end="")
e = err.read().decode(errors="replace")
if e.strip():
    print("[stderr]", e[:2000], file=sys.stderr)
c.close()
