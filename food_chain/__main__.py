"""CLI: python -m food_chain --train | --eval | --lv | --watch | --plots
        | --train-checkpoints | --learning-viz | --shock | --scenarios | --herd-train | --herd"""
import argparse
import sys

from . import config


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m food_chain",
                                description="먹이사슬 생태계 강화학습 (초식 토끼·사슴 = SARSA, 육식 여우·늑대 = Q-Learning)")
    p.add_argument("--train", action="store_true", help="학습 후 Q-Table · 학습 로그 저장")
    p.add_argument("--episodes", type=int, default=None, help="학습 episode 수")
    p.add_argument("--train-steps", type=int, default=None, help="학습 episode 길이")
    p.add_argument("--schedule", choices=("alternating", "joint"), default="alternating",
                   help="교대 학습(기본) / 동시 학습")
    p.add_argument("--train-seed", type=int, default=0)
    p.add_argument("--eval", action="store_true", help="random / rule / trained 비교")
    p.add_argument("--eval-ablation", action="store_true",
                   help="--eval에 '포식자 없음' 대조 실행을 추가(단독으로 써도 평가를 실행)")
    p.add_argument("--lv", action="store_true",
                   help="로트카-볼테라 유사성 측정(주기 · 포식자 지연 · 진폭). --policy rule|trained, "
                        "기본 seed 4개 × 8000 step, 외부 유입 끔")
    p.add_argument("--seeds", type=int, default=None,
                   help=f"평가 seed 수(--eval 기본 {config.EVAL_SEEDS}, --lv 기본 4)")
    p.add_argument("--steps", type=int, default=None,
                   help=f"평가 step 수(--eval 기본 {config.EVAL_STEPS}, --lv 기본 8000)")
    p.add_argument("--no-immigration", action="store_true",
                   help="--eval을 외부 유입 없이 실행(--lv는 원래 유입을 끈다)")
    p.add_argument("--immigration", action="store_true", help="--lv를 외부 유입을 켠 채 실행")
    p.add_argument("--results-dir", default=None, help="--eval / --lv CSV를 저장할 폴더")
    p.add_argument("--watch", action="store_true", help="뷰어 실행")
    p.add_argument("--policy", choices=("trained", "random", "rule"), default="trained")
    p.add_argument("--seed", type=int, default=42, help="뷰어 배치 seed")
    p.add_argument("--warmup", type=int, default=0,
                   help="뷰어를 띄우기 전에 미리 진행할 step 수(그래프에는 처음부터 다 나온다)")
    p.add_argument("--plots", action="store_true", help="차트 PNG 저장")
    # ── 추가 실험 · 시각화 ──
    p.add_argument("--train-checkpoints", action="store_true",
                   help="학습을 다시 돌려 10 episode마다 Q-Table 체크포인트만 저장(기존 Q-Table은 그대로)")
    p.add_argument("--learning-viz", action="store_true",
                   help="학습 과정 영상 · 행동 지도(data/results/learning/)")
    p.add_argument("--quick", action="store_true", help="--learning-viz를 짧게(확인용)")
    p.add_argument("--shock", action="store_true",
                   help="계층별 충격 실험(data/results/shock/). --policy rule|trained 하나만 하려면 --policy 지정")
    p.add_argument("--scenarios", action="store_true",
                   help="변수 실험: 화재 · 산성비 · 사람 · 돌연변이 · 강(data/results/scenarios/)")
    p.add_argument("--no-video", action="store_true", help="--scenarios에서 영상을 만들지 않음")
    p.add_argument("--herd-train", action="store_true", help="무리 생활 조건으로 새로 학습(data/q_tables_herd/)")
    p.add_argument("--herd", action="store_true", help="무리 생활 비교 실험(data/results/herd/)")
    args = p.parse_args(argv)
    policy_given = any(a == "--policy" or a.startswith("--policy=") for a in (argv or sys.argv[1:]))
    extra = (args.train_checkpoints or args.learning_viz or args.shock or args.scenarios
             or args.herd_train or args.herd)

    if args.eval_ablation:
        args.eval = True
    if not (args.train or args.eval or args.lv or args.watch or args.plots or extra):
        p.print_help()
        return 0

    for stream in (sys.stdout, sys.stderr):          # Windows 콘솔에서도 한글이 깨지지 않게
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    if args.train:
        from .train import train
        train(episodes=args.episodes, steps=args.train_steps, seed=args.train_seed,
              schedule=args.schedule)
    if args.eval:
        from .simulation import evaluate
        if args.no_immigration:
            config.IMMIGRATION_ENABLED = False
        evaluate(seeds=args.seeds, steps=args.steps, ablation=args.eval_ablation,
                 results_dir=args.results_dir)
    if args.lv:
        from .analysis import run_lv
        try:
            run_lv(policy=args.policy, seeds=args.seeds, steps=args.steps,
                   immigration=args.immigration, results_dir=args.results_dir)
        except FileNotFoundError as err:
            print(err)
            return 1
    if args.plots:
        from . import plots                           # 지연 import (matplotlib 필요)
        for path in plots.make_all(results_dir=str(config.RESULTS_DIR)):
            print(path)
    if args.train_checkpoints:
        from .train import train
        train(episodes=args.episodes, steps=args.train_steps, seed=args.train_seed,
              schedule=args.schedule, save=False, checkpoint_every=10,
              checkpoint_dir=config.Q_TABLE_DIR / "checkpoints")
    if args.learning_viz:
        from . import learning_viz
        try:
            learning_viz.make_all(quick=args.quick)
        except FileNotFoundError as err:
            print(err)
            return 1
    if args.shock:
        from . import shock
        pols = (args.policy,) if policy_given and args.policy != "random" else ("rule", "trained")
        seeds = tuple(range(1001, 1001 + (args.seeds or 3)))
        for path in shock.run_all(policies=pols, seeds=seeds,
                                  after=args.steps or 3000):
            print(path)
    if args.scenarios:
        from . import scenarios
        seeds = tuple(range(1001, 1001 + (args.seeds or 3)))
        pol = args.policy if args.policy != "random" else "trained"
        for path in scenarios.run_all(policy=pol, seeds=seeds, video=not args.no_video):
            print(path)
    if args.herd_train:
        from . import herd
        for reward in (False, True):              # C(보상 그대로) · D(무리 본능 보상)
            herd.train_herd(episodes=args.episodes, steps=args.train_steps, seed=args.train_seed,
                            reward=reward)
    if args.herd:
        from . import herd
        try:
            paths, _ = herd.compare(seeds=tuple(range(1001, 1001 + (args.seeds or 4))))
        except FileNotFoundError as err:
            print(err)
            return 1
        for path in paths:
            print(path)
    if args.watch:
        from .simulation import Simulation
        from . import viewer                          # 지연 import (tkinter 필요)
        try:
            sim = Simulation(seed=args.seed, policy_mode=args.policy)
        except FileNotFoundError as err:
            print(err)
            return 1
        if args.warmup > 0:
            # 화면 없이 미리 돌린다(뷰어 '최대' 속도보다 몇 배 빠르다). 모두 사라지면 거기서 멈춘다.
            print(f"뷰어를 띄우기 전에 {args.warmup} step을 미리 진행합니다...", flush=True)
            for t in range(1, args.warmup + 1):
                sim.step()
                if not sim.world.animals:
                    print(f"  turn {t}: 모든 동물이 사라져 미리 진행을 멈춥니다.")
                    break
                if t % 1000 == 0:
                    counts = " · ".join(f"{config.SPECIES_LABEL[s]} {sim.world.n_alive[s]}"
                                        for s in config.SPECIES)
                    print(f"  turn {t}: {counts}", flush=True)
        viewer.run(sim)
    return 0


if __name__ == "__main__":
    sys.exit(main())
