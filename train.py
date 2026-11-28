"""Обучение PPO на среде Real2SimPendulumEnv (Sim2Real-совместимая).

Обучение в три этапа:

- Этап 1: swing-up из нижнего положения.
- Этап 2: fine-tune swing-up с безопасным ограничением позиции.
- Этап 3: смешанные старты для баланса; checkpoint оценивается на полном
  сценарии из нижнего положения.

Запуск:                              .venv/bin/python train.py
Проверка после обучения:              .venv/bin/python check_success.py
"""
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.evaluation import evaluate_policy

from sim2real import Real2SimPendulumEnv

ROUND_1 = 800_000
ROUND_2 = 300_000
ROUND_3 = 1_000_000


def main():
    log_dir = "./logs/"
    os.makedirs(log_dir, exist_ok=True)

    env = Real2SimPendulumEnv(
        render_mode=None,
        episode_max_steps=3000,
        terminate_cart_distance=0.45,
        terminated_penalty=-10000.0,
    )
    print("Проверка среды на корректность (check_env)...")
    check_env(env)

    def make_eval_callback(eval_env, checkpoint_dir, n_eval_episodes=5):
        os.makedirs(checkpoint_dir, exist_ok=True)
        return EvalCallback(
            eval_env,
            best_model_save_path=checkpoint_dir,
            log_path=checkpoint_dir,
            eval_freq=10000,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            render=False,
        )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        tensorboard_log=os.path.join(log_dir, "tb_logs"),
    )

    # ---------------- Этап 1: swing-up на полном рельсе ----------------
    print(f"[Этап 1: swing-up] {ROUND_1} шагов...")
    try:
        model.learn(
            total_timesteps=ROUND_1,
            callback=make_eval_callback(env, os.path.join(log_dir, "swing_up")),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        model.save(os.path.join(log_dir, "interrupted_model"))
        return

    # ---------------- Этап 2: fine-tune с ограничением у края рельса ----------------
    print(f"[Этап 2: fine-tune с рельсом] {ROUND_2} шагов, terminated_penalty=-10000...")
    env_rail = Real2SimPendulumEnv(
        render_mode=None,
        episode_max_steps=3000,
        terminate_cart_distance=0.45,
        terminated_penalty=-10000.0,
    )
    model.set_env(env_rail)
    try:
        model.learn(
            total_timesteps=ROUND_2,
            callback=make_eval_callback(env_rail, os.path.join(log_dir, "rail_finetune")),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        model.save(os.path.join(log_dir, "interrupted_model"))
        return

    # ---------------- Этап 3: удержание колена наверху ----------------
    print(f"[Этап 3: balance] {ROUND_3} шагов...")
    env_balance = Real2SimPendulumEnv(
        render_mode=None,
        episode_max_steps=3000,
        init_pole_offset=0.25,
        init_pole_position="mixed",
        init_pole_up_probability=0.75,
        balance_reward=True,
        terminate_cart_distance=0.45,
        terminated_penalty=-10000.0,
    )
    eval_env = Real2SimPendulumEnv(
        render_mode=None,
        episode_max_steps=3000,
        init_pole_position="down",
        balance_reward=True,
        terminate_cart_distance=0.45,
        terminated_penalty=-10000.0,
    )
    model.set_env(env_balance)
    try:
        model.learn(
            total_timesteps=ROUND_3,
            callback=make_eval_callback(eval_env, log_dir, n_eval_episodes=10),
            progress_bar=True,
        )
    except KeyboardInterrupt:
        model.save(os.path.join(log_dir, "interrupted_model"))
        return

    model.save(os.path.join(log_dir, "final_model"))
    print("Обучение завершено! Модель сохранена в ./logs/final_model.zip")

    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=20, deterministic=True)
    print(f"\nФинальная eval: mean_reward={mean_r:.3f} (+/- {std_r:.3f})")
    print("Проверьте success rate: .venv/bin/python check_success.py")


if __name__ == "__main__":
    main()
