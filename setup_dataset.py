"""Fetch ASAP-AES and warm every model cache so the app can then run fully offline.

Dataset sources, tried in order:
  1. already present at data/asap-aes/training_set_rel3.tsv (and real: >= 10,000 essays)
  2. a local copy (.tsv or .zip) under ~/Downloads, ~/Documents or ~/Desktop
  3. Kaggle API:  kaggle competitions download -c asap-aes   (needs ~/.kaggle/kaggle.json + accepted rules)
  4. a URL you supply:  --url <link>  or  ASAP_URL=<link>
  5. synthetic placeholder data (clearly marked; train.py refuses it unless --allow-synthetic)
Then: MiniLM, LanguageTool and GloVe-100 are downloaded/cached and the common-word list is built.
"""
import argparse
import csv
import os
import random
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "data" / "asap-aes"
TSV = DATASET_DIR / "training_set_rel3.tsv"
SYNTHETIC_MARKER = DATASET_DIR / "SYNTHETIC_DATA_NOT_ASAP.txt"
MODELS = ROOT / "models"
GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
             "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz")
MIN_REAL_ROWS = 10000
PROMPT_RANGES = {1: (2, 12), 2: (1, 6), 3: (0, 3), 4: (0, 3), 5: (0, 4), 6: (0, 4), 7: (0, 30), 8: (0, 60)}


def count_rows(path: Path) -> int:
    try:
        with open(path, encoding="latin-1") as f:
            return sum(1 for _ in csv.DictReader(f, delimiter="\t"))
    except Exception:
        return 0


def is_real(path: Path) -> bool:
    return path.exists() and count_rows(path) >= MIN_REAL_ROWS


def install(source: Path) -> bool:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            member = next((n for n in zf.namelist() if n.endswith("training_set_rel3.tsv")), None)
            if member is None:
                return False
            with zf.open(member) as src, open(TSV, "wb") as dst:
                shutil.copyfileobj(src, dst)
    else:
        shutil.copyfile(source, TSV)
    if is_real(TSV):
        SYNTHETIC_MARKER.unlink(missing_ok=True)
        return True
    return False


def try_local() -> bool:
    print("1/4 Looking for a local copy...")
    for base in (Path.home() / "Downloads", Path.home() / "Documents", Path.home() / "Desktop"):
        if not base.exists():
            continue
        for pattern in ("**/training_set_rel3.tsv", "**/training_set_rel3.tsv.zip", "**/asap-aes.zip"):
            for candidate in base.glob(pattern):
                if candidate.resolve() == TSV.resolve():
                    continue
                if candidate.suffix == ".tsv" and not is_real(candidate):
                    continue
                if install(candidate):
                    print(f"   installed from {candidate}")
                    return True
    return False


def try_kaggle() -> bool:
    print("2/4 Trying the Kaggle API...")
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["kaggle", "competitions", "download", "-c", "asap-aes", "-p", str(DATASET_DIR)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        print(f"   Kaggle failed: {msg[-1] if msg else 'unknown error'}")
        print("   (A 403 usually means you must accept the competition rules at kaggle.com/c/asap-aes first.)")
        return False
    for z in DATASET_DIR.glob("*.zip"):
        ok = install(z)
        z.unlink()
        if ok:
            return True
    return is_real(TSV)


def try_url(url: str) -> bool:
    if not url:
        return False
    print(f"3/4 Downloading {url} ...")
    tmp = DATASET_DIR / ("download.zip" if url.endswith(".zip") else "download.tsv")
    try:
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, tmp)
        return install(tmp)
    except Exception as exc:
        print(f"   download failed: {exc}")
        return False
    finally:
        tmp.unlink(missing_ok=True)


def generate_synthetic(n: int = 500) -> None:
    print("4/4 No real data found. Writing SYNTHETIC placeholder data (not ASAP-AES).")
    essays = [
        "Technology helps students. It is good.",
        "Technology has changed school a lot. Students can find information fast, but some get distracted.",
        "Technology has transformed education. Digital tools personalise learning; however, schools must "
        "train teachers and protect privacy. In conclusion, thoughtful use matters most.",
    ]
    rng = random.Random(42)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with open(TSV, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["essay_id", "essay_set", "essay", "domain1_score"])
        for i in range(1, n + 1):
            p = (i - 1) % 8 + 1
            lo, hi = PROMPT_RANGES[p]
            k = rng.randrange(len(essays))
            score = round(lo + (hi - lo) * (k + 1) / (len(essays) + 1) + rng.gauss(0, 0.3))
            w.writerow([i, p, essays[k], max(lo, min(hi, score))])
    SYNTHETIC_MARKER.write_text("training_set_rel3.tsv is synthetic placeholder data generated by setup_dataset.py.\n")


def warm_models() -> None:
    print("\nWarming model caches...")
    from pipeline.common import get_embedder
    print(f"   MiniLM: {'ok' if get_embedder() is not None else 'unavailable (hashed fallback will be used)'}")
    from pipeline.stage1_gec import GECAnnotator
    print(f"   LanguageTool: {GECAnnotator().method}")

    glove_dir = MODELS / "glove"
    glove_dir.mkdir(parents=True, exist_ok=True)
    gz = glove_dir / "glove-wiki-gigaword-100.gz"
    if not (glove_dir / "glove100.npy").exists():
        if not gz.exists():
            print("   downloading GloVe-100 (~128 MB)...")
            try:
                urllib.request.urlretrieve(GLOVE_URL, gz)
            except Exception as exc:
                print(f"   GloVe download failed ({exc}); Stage 5b will use its MiniLM fallback.")
        if gz.exists():
            from pipeline.stage5b_semantic import build_glove_cache
            build_glove_cache()
    if (glove_dir / "glove100.npy").exists():
        vocab = (glove_dir / "glove100.vocab.txt").read_text().split("\n")
        (MODELS / "common_words_5000.txt").write_text("\n".join([w for w in vocab if w.isalpha()][:5000]))
        print("   GloVe-100: ok (common_words_5000.txt written)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("ASAP_URL", ""), help="direct link to training_set_rel3.tsv or .zip")
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args()

    if is_real(TSV):
        print(f"Dataset already present: {count_rows(TSV):,} essays")
    elif not (try_local() or try_kaggle() or try_url(args.url)):
        generate_synthetic()

    n = count_rows(TSV)
    kind = "SYNTHETIC placeholder" if SYNTHETIC_MARKER.exists() else "ASAP-AES"
    print(f"\nDataset ready: {n:,} essays ({kind}) at {TSV.relative_to(ROOT)}")
    if not args.skip_models:
        warm_models()


if __name__ == "__main__":
    main()
