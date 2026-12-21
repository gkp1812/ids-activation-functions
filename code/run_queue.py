import subprocess, sys, os, time, concurrent.futures as cf
cmds = [l.strip() for l in open("runs_queue.txt") if l.strip()]
os.makedirs("logs", exist_ok=True)
def go(i, c):
    t = time.time()
    with open(f"logs/job{i:02d}.log", "w") as f:
        r = subprocess.run(c, shell=True, stdout=f, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] job{i:02d} rc={r.returncode} {time.time()-t:.0f}s :: {c[:110]}", flush=True)
    return r.returncode
with cf.ThreadPoolExecutor(2) as ex:
    rcs = list(ex.map(lambda ic: go(*ic), enumerate(cmds)))
print("ALL DONE", rcs, flush=True)
