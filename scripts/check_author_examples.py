"""Compare Python probabilities to original Wolfram probabilities encoded in author rasters.

The published notebook overlays each probability p in color c at alpha .3 on
its original grayscale MRI g: RGB=.7*g+.3*c*p. Color-channel differences remove
g. Raster orientation is chosen using the grayscale MRI, never the predictions.
"""

from pathlib import Path
import argparse, base64, hashlib, json, re, struct, zlib, time
import numpy as np
from scipy.io import loadmat
import torch
from uniform_tissue_workbench.forknet_graph import read_checkpoint, make_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.source
    text = (root / "Main.nb").read_text()
    blocks = re.findall(r'RasterBox\[CompressedData\["(.*?)"\]', text, re.S)
    rasters = []
    for s in blocks:
        b = zlib.decompress(base64.b64decode("".join(s.split()).split(":", 1)[1]))
        assert b[:4] == b"!boR" and b"RawArray" in b[:50] and b"Real32" in b[:50]
        # Inspected header ends at byte 50: f[RawArray,"Real32", packed rank3].
        assert len(b) == 50 + 768 * 1280 * 3 * 4
        rasters.append(np.frombuffer(b, dtype="<f4", offset=50).reshape(768, 1280, 3))
    assert len(rasters) == 3
    x = loadmat(root / "data/mri_022_t1.mat")["mri_img_norm"]
    y = loadmat(root / "data/mri_022_t2.mat")["mri_img_norm"]
    registry = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "software/uniform_tissue_workbench/forknet_registry.json"
        ).read_text()
    )
    hashes = {r["filename"]: r["sha256"] for r in registry["files"]}
    # demo order: wm,gm,csf,dura,fat,muscle,skin,blood,cortical,cancellous,mucosa,cerebellarWM,cerebellarGM,vitreous,wholehead
    order = [
        (1, 2),
        (2, 3),
        (3, 3),
        (1, 4),
        (1, 1),
        (2, 1),
        (4, 1),
        (3, 4),
        (2, 2),
        (3, 1),
        (1, 3),
        (4, 2),
        (3, 2),
        (2, 4),
        (4, 3),
    ]
    colors = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [0, 1, 1],
            [1, 0, 1],
            [1, 0.5, 0],
            [1, 0.5, 0.5],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [0, 1, 1],
            [1, 0, 1],
            [1, 0.5, 0],
        ],
        float,
    )
    torch.set_num_threads(4)
    records = []
    for index, (direction, slc) in enumerate([("Axi", 149), ("Cor", 69), ("Sag", 89)]):
        im = (
            x[:, :, slc].T
            if direction == "Axi"
            else x[:, slc, :]
            if direction == "Cor"
            else x[slc, :, :]
        )
        other = (
            y[:, :, slc].T
            if direction == "Axi"
            else y[:, slc, :]
            if direction == "Cor"
            else y[slc, :, :]
        )
        image = rasters[index]
        gray = image[:256, :256, 1]
        transforms = [(k, flip) for k in range(4) for flip in [False, True]]

        def orient(v, transform):
            k, flip = transform
            return np.rot90(np.fliplr(v) if flip else v, k)

        transform = min(
            transforms, key=lambda t: float(np.mean((orient(im, t) * 0.7 - gray) ** 2))
        )
        gray_max = float(np.max(np.abs(orient(im, transform) * 0.7 - gray)))
        assert gray_max < 1e-6, "Author MRI raster mismatch"
        print(
            direction,
            "MRI raster maximum difference",
            gray_max,
            "transform",
            transform,
            flush=True,
        )
        outputs = {}
        for group in range(1, 5):
            name = f"FN4_{direction}_G{group}_50_4.wlnet"
            graph, arrays = read_checkpoint(root / "net" / name, hashes[name])
            model = make_model(graph, arrays)
            with torch.inference_mode():
                r = model(
                    {
                        "Input1": torch.from_numpy(im.copy())[None, None],
                        "Input2": torch.from_numpy(other.copy())[None, None],
                    }
                )
            for output, v in r.items():
                outputs[(group, int(output[-1]))] = v[0, 0].numpy()
        for tile, (group, output) in enumerate(order):
            c = colors[tile]
            i, j = np.unravel_index(np.argmax(np.abs(c[:, None] - c[None, :])), (3, 3))
            rgb = image[
                (tile // 5) * 256 : (tile // 5 + 1) * 256,
                (tile % 5) * 256 : (tile % 5 + 1) * 256,
            ]
            truth = (rgb[:, :, i] - rgb[:, :, j]) / (0.3 * (c[i] - c[j]))
            pred = orient(outputs[(group, output)], transform)
            delta = np.abs(truth - pred)
            record = dict(
                direction=direction,
                tile=tile,
                group=group,
                output=output,
                maximum_absolute_difference=float(delta.max()),
                mean_absolute_difference=float(delta.mean()),
                MRI_raster_maximum_difference=gray_max,
                raster_transform=list(transform),
            )
            records.append(record)
            print(json.dumps(record), flush=True)
    assert max(r["maximum_absolute_difference"] for r in records) < 1e-4, (
        "Author output comparison failed"
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(
            dict(
                comparisons=records,
                maximum_absolute_difference=max(
                    r["maximum_absolute_difference"] for r in records
                ),
                mean_absolute_difference=float(
                    np.mean([r["mean_absolute_difference"] for r in records])
                ),
                basis="Original cached author Wolfram inference renderings, algebraically inverted; not an original live Wolfram runtime",
                unassigned_G4_output4_not_covered=True,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
