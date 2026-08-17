"""Build orbit-wars-code-phase3.zip — phase2 layout + session-1 resume ckpt.

Copies every file from orbit-wars-code-phase2.zip byte-for-byte, then adds:
  ckpt_002263.pkl  (Phase-2 final — Phase-3 session-1 resume)

Keeps phase2's ckpt_000880.pkl and ckpt_000890.pkl for --seed-pool.
Overlays local train.py (supports multiple --seed-pool paths).
"""
import os
import pickle
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2_ZIP = os.path.join(HERE, "orbit-wars-code-phase2.zip")
OUT = os.path.join(HERE, "orbit-wars-code-phase3.zip")
PHASE2_CKPT = os.path.join(
    HERE, "run_2_outputs", "run2_phase_2_outputs", "ckpt_phase2.pkl")
RESUME_NAME = "ckpt_002263.pkl"
OVERLAY = ["train.py", "sim_jax.py"]


def _verify_resume_ckpt(path, expected_update):
    with open(path, "rb") as fh:
        upd = pickle.load(fh).get("update")
    if upd != expected_update:
        raise SystemExit(
            f"{path}: expected update {expected_update}, got {upd}")


def main():
    if not os.path.exists(PHASE2_ZIP):
        raise SystemExit(f"missing template zip: {PHASE2_ZIP}")
    if not os.path.exists(PHASE2_CKPT):
        raise SystemExit(f"missing Phase-2 final ckpt: {PHASE2_CKPT}")

    _verify_resume_ckpt(PHASE2_CKPT, 2263)

    with zipfile.ZipFile(PHASE2_ZIP, "r") as src, zipfile.ZipFile(
            OUT, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            if info.filename in OVERLAY:
                continue
            dst.writestr(info, src.read(info.filename))
        dst.write(PHASE2_CKPT, arcname=RESUME_NAME)
        for name in OVERLAY:
            path = os.path.join(HERE, name)
            if not os.path.exists(path):
                raise SystemExit(f"missing overlay: {path}")
            dst.write(path, arcname=name)

    with zipfile.ZipFile(PHASE2_ZIP) as z2, zipfile.ZipFile(OUT) as z3:
        n2 = {i.filename for i in z2.infolist()}
        n3 = {i.filename for i in z3.infolist()}
        expect = (n2 - set(OVERLAY)) | {RESUME_NAME} | set(OVERLAY)
        if n3 != expect:
            raise SystemExit(f"zip mismatch\n  extra: {n3 - expect}\n  missing: {expect - n3}")

    mb = os.path.getsize(OUT) / 1e6
    print(f"wrote {OUT} ({mb:.1f} MB)")
    print(f"  template : {PHASE2_ZIP}")
    print(f"  added    : {RESUME_NAME}")
    print(f"  pool ckpts: ckpt_000880.pkl, ckpt_000890.pkl, {RESUME_NAME}")
    print(f"  overlay  : {OVERLAY}")
    print("upload to Kaggle as dataset: orbit-wars-code-phase3")


if __name__ == "__main__":
    main()
