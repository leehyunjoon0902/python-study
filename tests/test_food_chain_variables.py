"""추가 기능 테스트: 변수(화재 · 산성비 · 사람 · 돌연변이 · 강) · 계층별 충격 · 무리 생활 · 학습 체크포인트.

실행: python -m unittest tests.test_food_chain_variables
"""
import tempfile
import unittest
from pathlib import Path

from food_chain import config, rl
from food_chain.simulation import make_controllers
from food_chain.world import World, FIRE, HUMAN, CULLED


def _world(seed=7, steps=0, policy="rule"):
    w = World(seed=seed, mode="eval")
    c = make_controllers(policy, w.seed)
    for _ in range(steps):
        w.step(c)
    return w, c


def _level(w, k):
    return (w.turn - w.eaten[k]) / w.regrow


class DefaultsUnchanged(unittest.TestCase):
    def test_variables_off_by_default(self):
        w, _ = _world()
        self.assertFalse(w.burning or w.humans or w.mutation or w.rivers or w.acid_active())
        self.assertFalse(w.herd)
        self.assertTrue(all(a.trait == 1.0 for a in w.animals))

    def test_capture_prob_identity(self):
        w, _ = _world()
        fox = next(a for a in w.animals if a.species == "fox")
        rab = next(a for a in w.animals if a.species == "rabbit")
        for p in (0.0, 0.12, 0.5, 1.0):
            self.assertEqual(w._capture_prob(fox, rab, p), p)

    def test_same_seed_same_result(self):
        a, ca = _world(seed=3, steps=150)
        b, cb = _world(seed=3, steps=150)
        self.assertEqual(a.n_alive, b.n_alive)


class Fire(unittest.TestCase):
    def test_fire_spreads_and_stops(self):
        w, c = _world(steps=20)
        self.assertEqual(w.start_fire(controllers=c), "화재")
        budget = round(config.FIRE_MAX_FRACTION * len(w.land_cells))
        for _ in range(400):
            w.step(c)
            if not w.burning:
                break
        f = w.fires[0]
        self.assertFalse(w.burning, "불이 꺼지지 않았다")
        self.assertGreater(f["cells"], 1)
        self.assertLessEqual(f["cells"], budget)
        self.assertIsNotNone(f["end"])
        burnt = [k for k in w.meadow_cells if w.burnt[k] >= 0]
        self.assertTrue(burnt)
        # 불탄 풀은 FIRE_REGROW_DELAY만큼 더 늦게 자란다
        k = burnt[0]
        self.assertEqual(w.eaten[k], w.burnt[k] + config.FIRE_REGROW_DELAY)

    def test_fire_kills_counted(self):
        w, c = _world(steps=10)
        old = config.FIRE_KILL_PROB
        config.FIRE_KILL_PROB = 1.0
        try:
            # 동물이 있는 식생 칸에서 시작
            k = next(a.row * w.cols + a.col for a in w.animals
                     if w.meadow[a.row * w.cols + a.col])
            w.start_fire(cell=k, controllers=c)
            self.assertGreaterEqual(w.metrics["deaths_rabbit_fire"] + w.metrics["deaths_deer_fire"]
                                    + w.metrics["deaths_fox_fire"] + w.metrics["deaths_wolf_fire"], 1)
            self.assertEqual(w.cause_total[FIRE], sum(w.fires[0]["killed"].values()))
        finally:
            config.FIRE_KILL_PROB = old

    def test_stats_ratio_never_negative(self):
        w, c = _world(steps=5)
        w.start_fire(controllers=c)
        for _ in range(30):
            w.step(c)
        st = w.stats()
        self.assertGreaterEqual(st["grass_ratio"], 0.0)
        self.assertGreaterEqual(st["browse_ratio"], 0.0)


class AcidRain(unittest.TestCase):
    def test_damage_and_slow_growth(self):
        w, c = _world(seed=11, steps=30)
        w2, c2 = _world(seed=11, steps=30)
        before = w.stats()["grass_ratio"]
        w.acid_rain(steps=200)
        self.assertTrue(w.acid_active())
        self.assertLess(w.stats()["grass_ratio"], before)
        # 동물 없이 식물 성장만 비교
        w.clear_animals()
        w2.clear_animals()
        w2.acid_rain(steps=0)              # 같은 피해, 성장 감속은 없음
        for _ in range(100):
            w.step(c)
            w2.step(c2)
        self.assertLess(w.stats()["grass_ratio"], w2.stats()["grass_ratio"])
        for _ in range(150):
            w.step(c)
        self.assertFalse(w.acid_active())


class Humans(unittest.TestCase):
    def test_humans_hunt_listed_species_only(self):
        w, c = _world(seed=5)
        old = dict(config.HUMAN_HUNT)
        config.HUMAN_HUNT.update({"wolf": 0.2, "fox": 0.2, "deer": 0.05})
        try:
            w.set_humans(True)
            for _ in range(30):
                w.step(c)
        finally:
            config.HUMAN_HUNT.clear()
            config.HUMAN_HUNT.update(old)
        self.assertEqual(w.metrics["deaths_rabbit_human"], 0)
        self.assertGreater(w.metrics["deaths_wolf_human"] + w.metrics["deaths_fox_human"], 0)
        self.assertEqual(w.cause_total[HUMAN], sum(w.metrics[f"deaths_{s}_human"] for s in config.SPECIES))
        self.assertEqual(w.set_humans(False), "사람 철수")
        self.assertIsNone(w.set_humans(False))


class Mutation(unittest.TestCase):
    def test_traits_vary_within_range(self):
        w, c = _world(seed=9)
        w.set_mutation(True)
        for _ in range(400):
            w.step(c)
        traits = [a.trait for a in w.animals]
        lo, hi = config.MUTATION_RANGE
        self.assertTrue(all(lo <= t <= hi for t in traits))
        self.assertTrue(any(t != 1.0 for t in traits), "새끼의 형질이 변하지 않았다")

    def test_capture_prob_scales_with_trait(self):
        w, _ = _world()
        fox = next(a for a in w.animals if a.species == "fox")
        rab = next(a for a in w.animals if a.species == "rabbit")
        fox.trait, rab.trait = 1.5, 1.0
        self.assertAlmostEqual(w._capture_prob(fox, rab, 0.12), 0.18)
        fox.trait, rab.trait = 1.0, 2.0
        self.assertAlmostEqual(w._capture_prob(fox, rab, 0.12), 0.06)
        fox.trait = 10.0
        self.assertEqual(w._capture_prob(fox, rab, 0.5), config.MUTATION_CATCH_CAP)


class River(unittest.TestCase):
    def test_river_adds_water_and_keeps_fords(self):
        w, c = _world(seed=21, steps=5)
        water0 = sum(w.water)
        self.assertEqual(w.add_river(controllers=c), "강")
        self.assertGreater(sum(w.water), water0)
        self.assertIsNone(w.add_river())
        # 동물은 물 위에 없다
        self.assertTrue(all(not w.water[a.row * w.cols + a.col] for a in w.animals))
        # 여울이 있어서 땅이 강으로 완전히 갈리지 않는다(가장 큰 구역이 땅의 대부분)
        self.assertGreater(w.region_cells[0], 0.8 * sum(w.region_cells))
        for _ in range(20):
            w.step(c)


class Shock(unittest.TestCase):
    def test_cull_and_damage_plants(self):
        w, c = _world(seed=4, steps=10)
        n = w.n_alive["rabbit"]
        k = w.cull("rabbit", 0.5, c)
        self.assertEqual(k, round(n * 0.5))
        self.assertEqual(w.n_alive["rabbit"], n - k)
        self.assertEqual(w.metrics["deaths_rabbit_culled"], k)
        self.assertEqual(w.cause_total[CULLED], k)
        g0 = w.stats()["grass_ratio"]
        w.damage_plants(0.5)
        self.assertLess(w.stats()["grass_ratio"], g0)

    def test_shock_run_small(self):
        from food_chain import shock
        run = shock.run_one("rule", 1001, 0.3, warmup=60, after=40, layers=("fox",))
        rows = shock.metrics(run)
        self.assertEqual({r["layer"] for r in rows}, {"noise", "fox"})
        fox = next(r for r in rows if r["layer"] == "fox")
        self.assertGreater(fox["removed"], 0)
        self.assertIn("cascade", fox)


class Herd(unittest.TestCase):
    def setUp(self):
        self._saved = (config.HERD_ENABLED, config.Q_TABLE_DIR, config.HERD_REWARD)

    def tearDown(self):
        config.HERD_ENABLED, config.Q_TABLE_DIR, config.HERD_REWARD = self._saved
        rl.configure()

    def test_state_shape_and_dilution(self):
        from food_chain import herd
        herd.enable(q_dir=tempfile.mkdtemp())
        self.assertEqual(rl.STATE_SHAPE["deer"][-1], rl.HERD_DIM)
        w = World(seed=2)
        deer = next(a for a in w.animals if a.species == "deer")
        obs = w.observe(deer)
        self.assertEqual(len(obs), len(rl.STATE_SHAPE["deer"]))
        self.assertIn(obs[-1], range(rl.HERD_DIM))
        rl.ENCODERS["deer"](obs)                 # 범위 안에서 인코딩된다
        wolf = next(a for a in w.animals if a.species == "wolf")
        k = w._herd_count(deer)
        expect = 0.2 / (1 + config.HERD_DILUTION * k)
        self.assertAlmostEqual(w._capture_prob(wolf, deer, 0.2), expect)

    def test_configure_restores(self):
        config.HERD_ENABLED = False
        rl.configure()
        self.assertEqual(rl.STATE_SHAPE["deer"], rl.HERBIVORE_SPRINT_SHAPE)


class Checkpoints(unittest.TestCase):
    def test_train_saves_checkpoints(self):
        from food_chain.train import train
        from food_chain import learning_viz
        d = Path(tempfile.mkdtemp())
        train(episodes=4, steps=20, save=False, out=None, checkpoint_every=2, checkpoint_dir=d)
        self.assertEqual(learning_viz.checkpoint_episodes(d), [0, 2, 4])
        tables = learning_viz.load_checkpoint(0, d)
        sc = learning_viz.policy_scores(tables)
        self.assertTrue(all(v["seen"] == 0 for v in sc.values()))   # 학습 전에는 아무것도 모름


if __name__ == "__main__":
    unittest.main()
