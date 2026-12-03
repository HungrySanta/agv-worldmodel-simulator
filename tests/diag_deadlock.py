"""일방통행이 없을 때와 있을 때, AGV가 10 step 이상 멈추는 경우와 그 원인을 센다(논문 4.2절의 근거).

조건: AGV 6대, seed 0, 300 에피소드 × 60 step, ego는 균등 무작위 행동.
멈춘 AGV가 10 step째 멈췄을 때, 그 AGV가 가려는 칸(선호 칸)을 막은 것이
  ego / 다른 AGV(5 step 이상 멈춰 있음) / 다른 AGV(움직이는 중) / 없음 중 무엇인지 센다.
사용: python tests/diag_deadlock.py → results/diag_deadlock.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wm.warehouse import NUM_ACTIONS, Warehouse  # noqa: E402


def run(one_way):
    env = Warehouse(12, 6, one_way=one_way)
    rng = np.random.default_rng(0)
    causes, stuck10, stuck30 = {}, 0, 0
    for _ in range(300):
        s = env.reset(rng)
        still = np.zeros(env.K, int)
        for _ in range(60):
            a = int(rng.integers(0, NUM_ACTIONS))
            n = env.step(s, a)
            for i in range(env.K):
                still[i] = still[i] + 1 if (n.pos[i] == s.pos[i]).all() else 0
                if still[i] == 30:
                    stuck30 += 1
                if still[i] == 10:
                    stuck10 += 1
                    pref = env.preferred(n, i)
                    if (n.ego == pref).all():
                        key = "ego"
                    else:
                        js = [j for j in range(env.K) if (n.pos[j] == pref).all()]
                        key = "none" if not js else ("agv(still)" if still[js[0]] >= 5 else "agv(moving)")
                    causes[key] = causes.get(key, 0) + 1
            s = n
    return {"stuck10": stuck10, "stuck30": stuck30, "causes": causes}


if __name__ == "__main__":
    out = {"no_one_way": run(False), "one_way": run(True)}
    print(json.dumps(out, ensure_ascii=False))
    Path("results").mkdir(exist_ok=True)
    Path("results/diag_deadlock.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
