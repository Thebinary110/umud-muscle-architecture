"""Recursively SFTP a directory (or files) back from the alpha DGX.
Usage: ALPHA_PW=... .venv/bin/python alpha_get.py remote_dir local_dir [remote2 local2 ...]
Skips files that already exist locally with the same size and a local mtime >= the remote mtime (safe to re-run)."""
import os
import stat
import sys
import time

import paramiko

pw = os.environ.get("ALPHA_PW") or sys.exit("ALPHA_PW not set")
t = paramiko.Transport((os.environ["ALPHA_HOST"], 22))
t.connect(username=os.environ["ALPHA_USER"], password=pw)
s = paramiko.SFTPClient.from_transport(t)
s.get_channel().settimeout(900)


def pull(remote, local, stats):
    st = s.stat(remote)
    if stat.S_ISDIR(st.st_mode):
        os.makedirs(local, exist_ok=True)
        for name in sorted(s.listdir(remote)):
            pull(f"{remote}/{name}", os.path.join(local, name), stats)
        return
    if os.path.exists(local) and os.path.getsize(local) == st.st_size and os.path.getmtime(local) >= st.st_mtime:
        stats["skip"] += 1
        return
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
    tmp = local + ".part"
    s.get(remote, tmp)
    os.replace(tmp, local)
    stats["files"] += 1
    stats["bytes"] += st.st_size


args = sys.argv[1:]
for remote, local in zip(args[::2], args[1::2]):
    t0, stats = time.time(), {"files": 0, "skip": 0, "bytes": 0}
    pull(remote, local, stats)
    print(f"get {remote} -> {local}: {stats['files']} files ({stats['bytes'] / 1e9:.2f} GB), "
          f"{stats['skip']} already present, {time.time() - t0:.0f}s", flush=True)
s.close(); t.close()
