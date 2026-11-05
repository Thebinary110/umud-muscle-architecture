"""SFTP files to the alpha DGX. Usage: ALPHA_PW=... .venv/bin/python alpha_put.py local1 remote1 [local2 remote2 ...]"""
import os
import sys
import time

import paramiko

pw = os.environ.get("ALPHA_PW") or sys.exit("ALPHA_PW not set")
t = paramiko.Transport((os.environ["ALPHA_HOST"], 22))
t.connect(username=os.environ["ALPHA_USER"], password=pw)
s = paramiko.SFTPClient.from_transport(t)
s.get_channel().settimeout(600)
args = sys.argv[1:]
for local, remote in zip(args[::2], args[1::2]):
    t0, size = time.time(), os.path.getsize(local)
    s.put(local, remote)
    print(f"put {local} -> {remote}: {size / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
s.close(); t.close()
