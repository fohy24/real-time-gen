"""Drift worker: ArcFace similarity of streamed frames to a reference face embedding.

Runs in the identity-harness venv (insightface + onnxruntime), on the CPU so it never competes with
the generator for the GPU. Protocol on stdin: a JSON header line {"id", "n", "h", "w"} followed by
n*h*w*3 bytes of RGB uint8. Replies one JSON line per request on stdout: {"id", "sims", "yaws", "ms"}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference ArcFace embedding (.npy), e.g. characters/<id>/ref_face.npy")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--det", type=int, default=640)
    args = ap.parse_args()

    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition", "landmark_3d_68"],
        providers=["CPUExecutionProvider"],
    )
    # insightface does not forward session options; rebuild the sessions with a bounded thread pool so
    # the worker leaves CPU for the generator's kernel launches.
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    for model in app.models.values():
        model.session = ort.InferenceSession(model.model_file, sess_options=so, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(args.det, args.det))

    ref = np.load(args.ref).astype(np.float32).reshape(-1)
    ref /= np.linalg.norm(ref)

    out = sys.stdout
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()
    inp = sys.stdin.buffer
    while True:
        line = inp.readline()
        if not line:
            break
        hdr = json.loads(line)
        n, h, w = int(hdr["n"]), int(hdr["h"]), int(hdr["w"])
        raw = read_exact(inp, n * h * w * 3)
        if raw is None:
            break
        frames = np.frombuffer(raw, np.uint8).reshape(n, h, w, 3)
        t0 = time.perf_counter()
        sims, yaws = [], []
        for f in frames:
            faces = app.get(np.ascontiguousarray(f[:, :, ::-1]))  # insightface wants BGR
            if not faces:
                sims.append(None)
                yaws.append(None)
                continue
            face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            e = face.normed_embedding
            sims.append(float(np.dot(ref, e / np.linalg.norm(e))))
            pose = getattr(face, "pose", None)
            yaws.append(float(pose[1]) if pose is not None else None)
        msg = {"id": hdr["id"], "sims": sims, "yaws": yaws, "ms": round((time.perf_counter() - t0) * 1000, 1)}
        out.write(json.dumps(msg) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
