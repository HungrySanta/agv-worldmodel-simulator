"""본 실험 데이터(seed별 캐시)를 미리 만든다. 학습과 따로 CPU에서 돌려 시간을 아낀다.
사용: python tests/make_cache.py configs/warehouse_real.json 4 0 1 2   (AGV 수, seed들)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_warehouse import load_splits  # noqa: E402
from wm.warehouse import Warehouse  # noqa: E402


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cfg["env"]["num_agvs"] = int(sys.argv[2])
    env = Warehouse(**cfg["env"])
    for seed in map(int, sys.argv[3:]):
        t0 = time.perf_counter()
        _, dt, cached = load_splits(env, cfg, seed)
        print(f"AGV {sys.argv[2]} seed {seed}: {'캐시 있음' if cached else f'생성 {dt:.0f}초'} ({time.perf_counter() - t0:.0f}초)", flush=True)


if __name__ == "__main__":
    main()
