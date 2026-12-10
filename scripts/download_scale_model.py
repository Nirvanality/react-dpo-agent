"""Fetch exact upstream bytes into the project using restartable HTTP range requests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from filelock import FileLock

OUT = Path("models/Qwen2.5-14B-Instruct")
META = Path("experiments/scale/model_manifest.json")
CHUNK = 16*1024**2


def verified(path, spec):
    if not path.exists() or path.stat().st_size != spec["size"]:
        return False
    if spec.get("lfs"):
        h = hashlib.sha256()
        expected = spec["lfs"]["sha256"]
    else:
        h = hashlib.sha1(f"blob {spec['size']}\0".encode())
        expected = spec["blobId"]
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2), b""):
            h.update(block)
    return h.hexdigest() == expected


def check_model():
    manifest=json.loads(META.read_text())
    specs=[s for s in manifest["siblings"] if s["rfilename"].endswith((".json",".safetensors")) or s["rfilename"]=="merges.txt"]
    stamp=Path("experiments/scale/weights_verified.json")
    identity={"revision":manifest["sha"],"files":{s["rfilename"]:[s["size"],(OUT/s["rfilename"]).stat().st_mtime_ns] for s in specs}}
    if stamp.exists() and json.loads(stamp.read_text())==identity:
        return
    for s in specs:
        if not verified(OUT/s["rfilename"],s):
            raise ValueError("Unverified model file: "+s["rfilename"])
    stamp.write_text(json.dumps(identity,indent=2))


def fetch(spec, revision, pool):
    name = spec["rfilename"]
    final = OUT/name
    if verified(final,spec):
        return
    size = spec["size"]
    urls = [f"https://modelscope.cn/models/Qwen/Qwen2.5-14B-Instruct/resolve/master/{name}",
            f"https://hf-mirror.com/Qwen/Qwen2.5-14B-Instruct/resolve/{revision}/{name}"]
    partial = OUT/(name+".parts")
    partial.mkdir(exist_ok=True)
    def one(lo):
        dest = partial/str(lo)
        end = min(lo+CHUNK,size)-1
        length = end-lo+1
        if dest.exists() and dest.stat().st_size==length:
            return dest
        for i in range(12):
            try:
                url=urls[i%2] + (f"?part={lo}&attempt={i}" if i>=2 else "")
                req = Request(url,headers={"Range":f"bytes={lo}-{end}"})
                start=time.monotonic()
                with urlopen(req,timeout=12) as r:
                    if r.status!=206 and not (r.status==200 and length==size):
                        raise ValueError(f"Unexpected status {r.status}")
                    if r.status==206 and r.headers.get("Content-Range")!=f"bytes {lo}-{end}/{size}":
                        raise ValueError("Range mismatch")
                    data=bytearray()
                    while len(data)<length:
                        block=r.read(min(256*1024,length-len(data)))
                        if not block:break
                        data.extend(block)
                        if time.monotonic()-start>45:
                            raise TimeoutError("Slow range response")
                if len(data)!=length:
                    raise ValueError("Length mismatch")
                stage=dest.with_suffix(".tmp")
                stage.write_bytes(data)
                stage.replace(dest)
                return dest
            except Exception as e:
                print(name,lo,i,type(e).__name__,flush=True)
                if i==11:raise
                time.sleep(min(8,1+i))
    offsets=range(0,size,CHUNK)
    staged=OUT/(name+".incoming")
    with staged.open("wb") as f:
        for p in pool.map(one,offsets):
            f.write(p.read_bytes())
    if not verified(staged,spec):
        raise ValueError("Fingerprint mismatch: "+name)
    staged.replace(final)
    for lo in offsets:
        (partial/str(lo)).unlink()
    partial.rmdir()
    print(name,size,"verified",flush=True)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    m=json.loads(META.read_text())
    with FileLock(str(OUT/"download.lock")), ThreadPoolExecutor(16) as pool:
        for entry in m["siblings"]:
            if entry["rfilename"].endswith((".json",".safetensors")) or entry["rfilename"]=="merges.txt":
                fetch(entry,m["sha"],pool)
    print("All files verified",flush=True)
