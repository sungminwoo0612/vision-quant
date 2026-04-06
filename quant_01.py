# https://www.ultralytics.com/ko/glossary/model-quantization
# https://www.ultralytics.com/ko/glossary/onnx-open-neural-network-exchange
import shutil
import subprocess
import sys
from pathlib import Path


QUANT_DIR = Path(__file__).parent / "quant"


def _move_to(export_path, out_dir: Path):
    """export 결과(파일 또는 디렉토리)를 out_dir 아래로 이동."""
    src = Path(export_path)
    if not src.exists():
        print(f"  [skip] {src} not found")
        return
    dst = out_dir / src.name
    if dst.exists():
        shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
    shutil.move(str(src), str(dst))
    print(f"  moved → {dst}")


def run_export(fmt: str):
    """각 포맷을 별도 subprocess로 실행하여 crash 격리."""
    result = subprocess.run(
        [sys.executable, __file__, "--format", fmt],
        capture_output=False,
    )
    if result.returncode != 0:
        print(f"[{fmt}] export failed (exit {result.returncode})")
    else:
        print(f"[{fmt}] export done ✅")


# ── 포맷별 export 로직 (subprocess worker로 호출됨) ──────────────────────────

def _export_tflite():
    from ultralytics import YOLO
    model = YOLO("yolo26n.pt")
    export = model.export(format="tflite", int8=True, data="coco8.yaml")
    # tflite는 saved_model 디렉토리 안에 생성됨
    saved_model_dir = Path(export).parent  # yolo26n_saved_model/
    _move_to(saved_model_dir, QUANT_DIR)


def _export_onnx():
    from ultralytics import YOLO
    model = YOLO("yolo26n.pt")
    export = model.export(format="onnx", dynamic=True)
    _move_to(export, QUANT_DIR)


def _export_openvino():
    from ultralytics import YOLO
    model = YOLO("yolo26n.pt")
    export = model.export(
        format="openvino",
        half=True,
        int8=True,
        data="coco8.yaml",
    )
    _move_to(export, QUANT_DIR)


def _export_tensorrt():
    import torch
    if not torch.cuda.is_available():
        print("[tensorrt] skipped — CUDA unavailable (check driver version)")
        return
    from ultralytics import YOLO
    model = YOLO("yolo26n.pt")
    export = model.export(
        format="engine",
        half=True,
        device=0,
        workspace=4,
    )
    _move_to(export, QUANT_DIR)


# ── 진입점 ───────────────────────────────────────────────────────────────────

EXPORTERS = {
    "tflite":   _export_tflite,
    "onnx":     _export_onnx,
    "openvino": _export_openvino,
    "tensorrt": _export_tensorrt,
}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--format", default=None)
    args, _ = parser.parse_known_args()

    QUANT_DIR.mkdir(parents=True, exist_ok=True)

    if args.format:
        # subprocess worker 모드
        EXPORTERS[args.format]()
    else:
        # 메인 프로세스: 각 포맷을 순서대로 격리 실행
        # tflite는 crash 가능성이 있으므로 마지막에
        for fmt in ["onnx", "openvino", "tensorrt", "tflite"]:
            print(f"\n{'='*50}")
            print(f"[{fmt}] starting...")
            run_export(fmt)
