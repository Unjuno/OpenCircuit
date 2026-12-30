from book import *
import hashlib


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def paths():
    return [Path("/tmp/oc-" + n) for n in json.loads(Path(__file__).with_name("sources.json").read_text())]


def manifest():
    return {
        p.name: {
            f: digest(p / f)
            for f in ["config.json", "tokenizer.json", "model.safetensors"]
        }
        for p in paths()
    }


def fp(m):
    h = hashlib.sha256()
    for name, v in m.named_parameters():
        h.update(name.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()
