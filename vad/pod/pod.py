"""Client for the pod agent: python pod.py exec "cmd" | bg ID "cmd" | log ID [tail] | put local remote | get remote local."""
import json, os, sys, time, requests
cfg = json.load(open(os.path.expanduser("~/.pod.json")))
URL = f"https://{cfg['pod']}-8000.proxy.runpod.net"; H = {"X-Token": cfg["token"]}

def call(method, path, **kw):
    for i in range(8):
        try:
            r = requests.request(method, URL + path, headers=H, timeout=kw.pop("timeout", 100), **kw)
            if r.status_code in (502, 503, 504, 524): raise RuntimeError(r.status_code)
            return r
        except Exception as e:
            if i == 7: raise
            time.sleep(3 * (i + 1))

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "exec":
        j = call("POST", "/exec", json={"cmd": a[1], "timeout": 90}).json(); print(j["out"], end=""); sys.exit(j["rc"] if j["rc"] >= 0 else 1)
    elif a[0] == "bg":
        print(call("POST", "/exec", json={"cmd": a[2], "bg": True, "id": a[1]}).json())
    elif a[0] == "log":
        j = call("GET", f"/log?id={a[1]}&tail={a[2] if len(a) > 2 else 3000}").json(); print(j["log"]); print("--", "running" if j["running"] else f"rc={j['rc']}")
    elif a[0] == "put":
        data = open(a[1], "rb").read(); CH = 50 << 20
        for i in range(0, max(len(data), 1), CH):
            call("POST", f"/file?path={a[2]}" + ("&append=1" if i else ""), data=data[i:i + CH], timeout=300)
        print("put", len(data))
    elif a[0] == "get":
        open(a[2], "wb").write(call("GET", f"/file?path={a[1]}", timeout=600).content); print("got", os.path.getsize(a[2]))
