"""먹이사슬 시뮬레이션 뷰어 실행 파일.

VS Code에서 이 파일을 열고 오른쪽 위의 ▶(Run Python File) 버튼을 누르면 뷰어가 뜬다.
명령어로는 `python run_viewer.py`와 같다.

아래 세 값만 바꾸면 된다.
"""
from food_chain.__main__ import main

# 'rule'    = 규칙 기반 정책(사람이 짠 규칙, 포식자–피식자 진동이 크게 보인다)
# 'trained' = 학습된 정책(강화학습으로 채운 Q-Table, data/q_tables 필요)
# 'random'  = 무작위 정책(비교용, 곧 멸종한다)
POLICY = "trained"

# 동물 · 지형의 초기 배치를 정하는 번호. 바꾸면 다른 지도에서 시작한다.
# 1002 = 서식지 단편화 실험 그래프(data/results/plots/fragmentation_lv_seed1002.png)와 같은 세계.
SEED = 1002

# 뷰어를 띄우기 전에 미리 진행할 step 수(0이면 turn 0부터 본다).
# 여우–토끼 진동 주기가 2,000~4,000 step이라, 도로를 놓기 전에 진동이 몇 번 보이려면 8,000 정도가 좋다.
# 미리 진행한 구간도 개체수 그래프에는 처음부터 다 나온다(약 40초 걸림).
WARMUP_STEPS = 8000

if __name__ == "__main__":
    main(["--watch", "--policy", POLICY, "--seed", str(SEED), "--warmup", str(WARMUP_STEPS)])
