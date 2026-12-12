
"""Check the checkpoint's label order, preprocessing and inference speed."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
SERVER = "https://datasets-server.huggingface.co/"
DATA = "tanganke/stanford_cars"
MODEL_DATA = "zededa/stanford-cars"

def read_url(url):
    for retry in range(3):
        try:
            with urlopen(url, timeout=15) as response:
                return response.read()
        except OSError:
            if retry == 2:
                raise
            sleep(1 + retry)

def dataset_api(endpoint, **parameters):
    return json.loads(read_url(SERVER + endpoint + "?" + urlencode(parameters)))

def dataset_labels(dataset):
    path = WORK / f"{dataset.split('/')[0]}-labels.json"
    if not path.exists():
        info = dataset_api("info", dataset=dataset)["dataset_info"]["default"]
        path.write_text(json.dumps(info["features"]["label"]["names"], indent=2))
    return [label.replace("Ram C_V", "Ram C/V") for label in json.loads(path.read_text())]

def pilot_row(index):
    path = WORK / "pilot-images" / f"{index}.jpg"
    meta = path.with_suffix(".json")
    if meta.exists() and path.exists():
        return json.loads(meta.read_text()), path
    data = dataset_api("rows", dataset=DATA, config="default", split="test",
                       offset=index, length=1)["rows"][0]
    row = data["row"]
    path.write_bytes(read_url(row["image"]["src"]))
    entry = {"index": data["row_idx"], "label": row["label"]}
    meta.write_text(json.dumps(entry))
    return entry, path

def model_session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    return ort.InferenceSession(str(WORK / "resnet50_cars_enhanced.onnx"),
                                sess_options=options, providers=["CPUExecutionProvider"])

def transform(path, geometry, radius=0):
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
    if geometry == "square":
        image = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    else:
        w, h = rgb.size
        scale = 256 / min(w, h)
        resized = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
        w, h = resized.size
        x, y = (w - 224) // 2, (h - 224) // 2
        image = resized.crop((x, y, x + 224, y + 224))
    return image.filter(ImageFilter.GaussianBlur(radius)) if radius else image

def make_batch(images, normalization="imagenet"):
    x = np.stack([np.asarray(im) for im in images]).astype(np.float32) / 255.0
    if normalization == "imagenet":
        x -= np.array([.485, .456, .406], dtype=np.float32)
        x /= np.array([.229, .224, .225], dtype=np.float32)
    elif normalization == "centered":
        x = x * 2 - 1
    return np.ascontiguousarray(np.transpose(x, (0, 3, 1, 2)))

def predict(session, images, normalization="imagenet"):
    values = session.run(None, {"input": make_batch(images, normalization)})[0]
    return values.argmax(axis=1)

def main():
    (WORK / "pilot-images").mkdir(exist_ok=True)
    public_labels = dataset_labels(DATA)
    model_labels = dataset_labels(MODEL_DATA)
    assert len(model_labels) == len(public_labels) == 196
    assert set(public_labels) == set(model_labels), "Reconcile the label names before scoring."
    print("Aligned label names; numeric ID disagreements:", sum(a != b for a, b in zip(public_labels, model_labels)), flush=True)
    rng = np.random.default_rng(507)
    indices = np.linspace(0, 8041, 25, dtype=int)
    picks = [int(rng.integers(a, b)) for a, b in zip(indices, indices[1:])]
    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(pilot_row, picks))
    print("Pilot rows:",len(rows),"classes:",len({entry["label"] for entry,_ in rows}), flush=True)
    target = np.array([public_labels[entry["label"]] for entry, _ in rows])
    session = model_session()
    candidates = []
    for geometry in ("square", "crop"):
        images = [transform(path, geometry) for _, path in rows]
        for norm in ("imagenet", "centered", "unit"):
            ids = np.concatenate([predict(session, images[i:i+8], norm) for i in range(0, len(images), 8)])
            scores = {tag: int(np.sum(np.array(labels)[ids] == target))
                      for tag, labels in (("model",model_labels),("public",public_labels))}
            print(geometry,norm,scores,flush=True)
            candidates.append((scores["model"],geometry,norm))
    # An otherwise tied pilot uses ImageNet normalization and direct square resize.
    correct, geometry, norm = max(candidates, key=lambda row: (row[0],row[2]=="imagenet",row[1]=="square"))
    n_versions = 0
    started = perf_counter()
    for radius in (0,2,5):
        for i in range(0,len(rows),8):
            images=[transform(path,geometry,radius) for _,path in rows[i:i+8]]
            predict(session,images,norm)
            n_versions += len(images)
    elapsed=perf_counter()-started
    summary={"indices":picks,"clean_correct":correct,"images":len(rows),
             "geometry":geometry,"normalization":norm,"radii":[0,2,5],
             "seconds":elapsed,"versions_per_second":n_versions/elapsed}
    print(json.dumps(summary),flush=True)
    (WORK / "pilot.json").write_text(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
