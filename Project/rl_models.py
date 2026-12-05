"""CPU NumPy implementations of A2C, PPO and DDPG for batched daily trading.

The algorithms use separate actor and critic networks. An actor has two 64-unit
tanh layers and one bounded output per stock. Policies can be saved without a
Python pickle. Training uses a fixed positive rescaling of the monetary reward.
"""

from pathlib import Path

import numpy as np


HIDDEN = 64
BASE_FEATURES = 181
GAMMA = 0.99
OBS_REWARD_FACTOR = 0.01  # Environment returns KRW profit * 1e-4.
MODEL_SETTINGS = {
    "implementation": "NumPy batched actor-critic, research reimplementation",
    "hidden_layers": [HIDDEN, HIDDEN],
    "activation": "tanh",
    "gamma": GAMMA,
    "learner_reward_multiplier": OBS_REWARD_FACTOR,
    "PPO": {"horizon": 32, "epochs": 4, "minibatches": 8, "clip": 0.2,
            "gae_lambda": 0.95, "entropy": 0.005, "actor_lr": 0.0003},
    "A2C": {"horizon": 8, "n_step_lambda": 1.0, "entropy": 0.01, "actor_lr": 0.0007},
    "DDPG": {"batch": 64, "target_tau": 0.005, "ou_sigma": 0.5, "ou_theta": 0.15,
             "actor_lr": 0.0003, "max_replay": 100000, "replay_updates_per_vector_step": 1},
    "critic_lr": 0.001,
    "value_regression": "Huber",
    "optimizer": "Adam with per-network global gradient norm limit 1",
    "policy": "tanh squashed Gaussian for A2C/PPO, deterministic tanh for DDPG"
}


class Network:
    def __init__(self, input_size, output_size, seed, output_gain, reference_inputs):
        first, middle, last = (np.random.default_rng(s) for s in seed.spawn(3))
        # Preserve all shared input weights when the rank feature is appended.
        limit = np.sqrt(3 / reference_inputs)
        self.w1 = first.uniform(-limit, limit, (input_size, HIDDEN)).astype("f")
        self.b1 = np.zeros(HIDDEN, dtype="f")
        self.w2 = middle.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, HIDDEN)).astype("f")
        self.b2 = np.zeros(HIDDEN, dtype="f")
        self.w3 = last.normal(0, output_gain / np.sqrt(HIDDEN), (HIDDEN, output_size)).astype("f")
        self.b3 = np.zeros(output_size, dtype="f")
        self.parameters = [self.w1, self.b1, self.w2, self.b2, self.w3, self.b3]

    def forward(self, obs):
        h1 = np.tanh(obs @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3, (h1, h2)

    def gradients(self, obs, hidden, grad_out):
        # grad_out already includes the reduction for a minibatch mean.
        h1, h2 = hidden
        dh2 = (grad_out @ self.w3.T) * (1 - h2 * h2)
        dh1 = (dh2 @ self.w2.T) * (1 - h1 * h1)
        return [obs.T @ dh1, dh1.sum(axis=0), h1.T @ dh2, dh2.sum(axis=0),
                h2.T @ grad_out, grad_out.sum(axis=0)]

    def input_gradient(self, hidden):
        # For the scalar Q critic: derivative of Q per sample, wrt all inputs.
        h1, h2 = hidden
        dh2 = (1 - h2 * h2) * self.w3[:, 0]
        return ((dh2 @ self.w2.T) * (1 - h1 * h1)) @ self.w1.T

    def blend_from(self, other, fraction):
        for target, source in zip(self.parameters, other.parameters):
            target += fraction * (source - target)


class Adam:
    def __init__(self, parameters, learning_rate):
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.m = [np.zeros_like(p) for p in parameters]
        self.v = [np.zeros_like(p) for p in parameters]
        self.step = 0

    def update(self, grads, clip=1.0):
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite network gradient")
        scale = min(1.0, clip / max(norm, 1e-12))
        self.step += 1
        lr = self.learning_rate * np.sqrt(1 - 0.999 ** self.step) / (1 - 0.9 ** self.step)
        for param, m, v, grad in zip(self.parameters, self.m, self.v, grads):
            grad = grad * scale
            m *= 0.9
            m += 0.1 * grad
            v *= 0.999
            v += 0.001 * grad * grad
            param -= lr * m / (np.sqrt(v) + 1e-8)


class Policy:
    def __init__(self, actor, algorithm, training_steps=0):
        self.actor = actor
        self.algorithm = algorithm
        self.training_steps = training_steps

    def predict(self, obs):
        mean, _ = self.actor.forward(np.asarray(obs, dtype="f"))
        return np.tanh(mean)

    def save(self, path):
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, w1=self.actor.w1, b1=self.actor.b1,
                                w2=self.actor.w2, b2=self.actor.b2, w3=self.actor.w3, b3=self.actor.b3,
                                algorithm=self.algorithm, training_steps=self.training_steps)


def load_policy(path):
    with np.load(path, allow_pickle=False) as saved:
        actor = Network(saved["w1"].shape[0], saved["b3"].size,
                        np.random.SeedSequence(0), 1.0, BASE_FEATURES)
        for name in ("w1", "b1", "w2", "b2", "w3", "b3"):
            getattr(actor, name)[:] = saved[name]
        return Policy(actor, str(saved["algorithm"]), int(saved["training_steps"]))


def _log_prob(action, mean, log_std):
    # Ratios and gradients of the squashed Gaussian need only its normal term.
    # The same tanh Jacobian at each recorded action cancels in PPO's ratio.
    return (-0.5 * ((action - mean) / np.exp(log_std)) ** 2 - log_std).sum(axis=-1)


def _train_on_policy(algorithm, env, steps, seeds):
    is_ppo = algorithm == "PPO"
    actor = Network(env.obs_dim, env.action_dim, seeds[0], 0.5, BASE_FEATURES)
    critic = Network(env.obs_dim, 1, seeds[1], 1.0, BASE_FEATURES)
    rng = np.random.default_rng(seeds[2])
    log_std = np.full(env.action_dim, np.log(0.50), dtype="f")
    actor_opt = Adam(actor.parameters + [log_std], 0.0003 if is_ppo else 0.0007)
    critic_opt = Adam(critic.parameters, 0.001)
    obs = env.reset(np.random.default_rng(seeds[3]))
    performed = 0
    while performed < steps:
        horizon = min(32 if is_ppo else 8, (steps - performed) // env.n_envs)
        shape = (horizon, env.n_envs)
        states = np.empty((*shape, env.obs_dim), dtype="f")
        actions = np.empty((*shape, env.action_dim), dtype="f")
        rewards = np.empty(shape, dtype="f")
        masks = np.empty(shape, dtype="f")
        values = np.empty(shape, dtype="f")
        old_logp = np.empty(shape, dtype="f")
        for t in range(horizon):
            states[t] = obs
            mean, _ = actor.forward(obs)
            values[t] = critic.forward(obs)[0][:, 0]
            actions[t] = mean + np.exp(log_std) * rng.standard_normal(mean.shape, dtype="f")
            old_logp[t] = _log_prob(actions[t], mean, log_std)
            obs, reward, done = env.step(np.tanh(actions[t]))
            rewards[t] = np.asarray(reward).reshape(-1) * OBS_REWARD_FACTOR
            masks[t] = 1 - np.asarray(done, dtype="f").reshape(-1)
        performed += horizon * env.n_envs

        # PPO uses generalized advantage estimation. With lambda=1 the A2C
        # target is the bootstrapped n-step return across the current rollout.
        next_value = critic.forward(obs)[0][:, 0]
        next_adv = np.zeros(env.n_envs, dtype="f")
        adv = np.empty_like(values)
        lam = 0.95 if is_ppo else 1.0
        for t in reversed(range(horizon)):
            delta = rewards[t] + GAMMA * masks[t] * next_value - values[t]
            next_adv = delta + GAMMA * lam * masks[t] * next_adv
            adv[t] = next_adv
            next_value = values[t]
        targets = (values + adv).reshape(-1)
        adv = adv.reshape(-1)
        adv = (adv - adv.mean()) / max(float(adv.std()), 1e-6)
        states = states.reshape(-1, env.obs_dim)
        actions = actions.reshape(-1, env.action_dim)
        old_logp = old_logp.reshape(-1)
        count = adv.size
        batch_size = max(16, (count + 7) // 8) if is_ppo else count
        for _ in range(4 if is_ppo else 1):
            order = rng.permutation(count) if is_ppo else np.arange(count)
            for start in range(0, count, batch_size):
                ix = order[start:start + batch_size]
                x, a = states[ix], actions[ix]
                mean, hidden = actor.forward(x)
                weight = adv[ix]
                if is_ppo:
                    ratio = np.exp(np.clip(_log_prob(a, mean, log_std) - old_logp[ix], -15, 15))
                    active = ~(((weight > 0) & (ratio > 1.2)) |
                               ((weight < 0) & (ratio < 0.8)))
                    weight = weight * ratio * active
                # Minimize negative surrogate; differentiate w.r.t. mean and
                # log standard deviation, with base-Gaussian entropy bonus.
                centered = a - mean
                inv_var = np.exp(-2 * log_std)
                multiplier = -weight[:, None] / len(ix)
                dm = multiplier * centered * inv_var
                ds = (multiplier * (centered * centered * inv_var - 1)).sum(axis=0)
                ds -= 0.005 if is_ppo else 0.01
                actor_opt.update(actor.gradients(x, hidden, dm) + [ds])
                np.clip(log_std, -2.0, 0.0, out=log_std)
                v, vh = critic.forward(x)
                # Huber value regression limits the effect of exceptional P&L.
                dv = np.clip(v[:, 0] - targets[ix], -1, 1)[:, None] / len(ix)
                critic_opt.update(critic.gradients(x, vh, dv))
    return Policy(actor, algorithm, performed)


def _train_ddpg(env, steps, seeds):
    actor = Network(env.obs_dim, env.action_dim, seeds[0], 0.5, BASE_FEATURES)
    q_inputs = env.obs_dim + env.action_dim
    critic = Network(q_inputs, 1, seeds[1], 1.0, BASE_FEATURES + env.action_dim)
    target_actor = Network(env.obs_dim, env.action_dim, seeds[4], 0.5, BASE_FEATURES)
    target_critic = Network(q_inputs, 1, seeds[5], 1.0, BASE_FEATURES + env.action_dim)
    target_actor.blend_from(actor, 1.0)
    target_critic.blend_from(critic, 1.0)
    actor_opt = Adam(actor.parameters, 0.0003)
    critic_opt = Adam(critic.parameters, 0.001)
    rng = np.random.default_rng(seeds[2])
    obs = env.reset(np.random.default_rng(seeds[3]))
    capacity = min(steps, 100000)
    states = np.empty((capacity, env.obs_dim), dtype="f")
    actions = np.empty((capacity, env.action_dim), dtype="f")
    next_states = np.empty_like(states)
    rewards = np.empty(capacity, dtype="f")
    masks = np.empty(capacity, dtype="f")
    noise = np.zeros((env.n_envs, env.action_dim), dtype="f")
    warmup = min(512, max(32, steps // 8))
    batch_size = 64
    for performed in range(0, steps, env.n_envs):
        noise += -0.15 * noise + 0.50 * rng.standard_normal(noise.shape, dtype="f")
        if performed < warmup:
            action = rng.uniform(-1, 1, noise.shape).astype("f")
        else:
            mean, _ = actor.forward(obs)
            action = np.clip(np.tanh(mean) + noise, -1, 1)
        ix = np.arange(performed, performed + env.n_envs) % capacity
        states[ix] = obs
        obs, rew, done = env.step(action)
        done = np.asarray(done, dtype=bool).reshape(-1)
        actions[ix], next_states[ix] = action, obs
        rewards[ix] = np.asarray(rew).reshape(-1) * OBS_REWARD_FACTOR
        masks[ix] = 1 - done.astype("f")
        noise[done] = 0
        available = min(performed + env.n_envs, capacity)
        if available < max(32, warmup):
            continue
        # One replay/actor update for each vectorized step.
        batch = rng.integers(available, size=batch_size)
        x, next_x = states[batch], next_states[batch]
        next_action = np.tanh(target_actor.forward(next_x)[0])
        next_q = target_critic.forward(np.column_stack((next_action, next_x)))[0][:, 0]
        target = rewards[batch] + GAMMA * masks[batch] * next_q
        qa = np.column_stack((actions[batch], x))
        q, q_hidden = critic.forward(qa)
        dq = np.clip(q[:, 0] - target, -1, 1)[:, None] / batch_size
        critic_opt.update(critic.gradients(qa, q_hidden, dq))
        mean, hidden = actor.forward(x)
        prediction = np.tanh(mean)
        _, q_hidden = critic.forward(np.column_stack((prediction, x)))
        da = -critic.input_gradient(q_hidden)[:, :env.action_dim] / batch_size
        actor_opt.update(actor.gradients(x, hidden, da * (1 - prediction * prediction)))
        target_actor.blend_from(actor, 0.005)
        target_critic.blend_from(critic, 0.005)
    return Policy(actor, "DDPG", steps)


def train_model(algorithm, env, total_steps, seed):
    """Fit one fresh policy, counting each independent portfolio transition."""
    algorithm = algorithm.upper()
    if total_steps <= 0 or total_steps % env.n_envs:
        raise ValueError("total_steps must be positive and divisible by env.n_envs")
    if algorithm not in {"A2C", "PPO", "DDPG"}:
        raise ValueError(f"unsupported algorithm {algorithm}")
    seeds = np.random.SeedSequence(seed).spawn(6)
    if algorithm == "DDPG":
        return _train_ddpg(env, total_steps, seeds)
    return _train_on_policy(algorithm, env, total_steps, seeds)
