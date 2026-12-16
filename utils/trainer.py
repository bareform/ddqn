from models import DDQN

import os
import random
from collections import deque

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import torchutils

def parse_args():
    parser = torchutils.ArgumentParser("Simple training loop.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Pretrained training configuration.",
    )
    parser.add_argument(
        "--environment",
        type=str,
        default="breakout-v5",
        choices=["breakout-v5", "pong-v5", "spaceinvaders-v5", "boxing-v5"],
        help="Environment to train on. Must be one of: `breakout-v5`, `pong-v5`, `spaceinvaders-v5`, `boxing-v5` (default: breakout-v5).",
    )
    parser.add_argument(
        "--n_steps",
        type=int,
        default=10000000,
        help="Number of iterations to train for (default: 10000000).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate (default: 0.0001).",
    )
    parser.add_argument(
        "--adam_beta1",
        type=float,
        default=0.9,
        help="Adam beta1 (default: 0.9).",
    )
    parser.add_argument(
        "--adam_beta2",
        type=float,
        default=0.999,
        help="Adam beta2 (default: 0.999).",
    )
    parser.add_argument(
        "--adam_eps",
        type=float,
        default=1.5e-4,
        help="Adam epsilon (default: 0.00015).",
    )
    parser.add_argument(
        "--buffer_size",
        type=int,
        default=200000,
        help="Replay buffer capacity in transitions (default: 200000).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor (default: 0.99).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Minibatch size sampled from the replay buffer (default: 32).",
    )
    parser.add_argument(
        "--learning_starts",
        type=int,
        default=80000,
        help="Environment steps before gradient updates begin (default: 80000).",
    )
    parser.add_argument(
        "--train_frequency",
        type=int,
        default=4,
        help="Environment steps between training updates (default: 4).",
    )
    parser.add_argument(
        "--gradient_steps",
        type=int,
        default=1,
        help="Gradient updates per training step (default: 1).",
    )
    parser.add_argument(
        "--gradient_clip_norm",
        type=float,
        default=10.0,
        help="Maximum gradient norm (default: 10.0).",
    )
    parser.add_argument(
        "--frame_skip",
        type=int,
        default=4,
        help="Number of emulator frames per agent action (default: 4).",
    )
    parser.add_argument(
        "--target_update_frequency",
        type=int,
        default=10000,
        help="Environment steps between target-network updates (default: 10000).",
    )
    parser.add_argument(
        "--exploration_rate",
        type=float,
        default=0.1,
        help="Percentage of training steps over which epsilon is annealed (default: 0.1).",
    )
    parser.add_argument(
        "--exploration_initial_eps",
        type=float,
        default=1.0,
        help="Initial epsilon for epsilon-greedy exploration (default: 1.0).",
    )
    parser.add_argument(
        "--exploration_final_eps",
        type=float,
        default=0.01,
        help="Final epsilon for epsilon-greedy exploration (default: 0.01).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=1,
        help="Number of hidden layers in the network (default: 1).",
    )
    parser.add_argument(
        "--W",
        type=int,
        default=512,
        help="Hidden layer width (default: 512).",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=os.path.join(".", "checkpoints"),
        help="Directory to write the final checkpoint to (default: ./checkpoints).",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0).",
    )
    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    torchutils.set_seed(args.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    gym.register_envs(ale_py)

    if args.environment == "breakout-v5":
        env = gym.make(
            "ALE/Breakout-v5",
            frameskip=1,
            repeat_action_probability=0.0,
        )
    elif args.environment == "pong-v5":
        env = gym.make(
            "ALE/Pong-v5",
            frameskip=1,
            repeat_action_probability=0.0,
        )
    elif args.environment == "spaceinvaders-v5":
        env = gym.make(
            "ALE/SpaceInvaders-v5",
            frameskip=1,
            repeat_action_probability=0.0,
        )
    elif args.environment == "boxing-v5":
        env = gym.make(
            "ALE/Boxing-v5",
            frameskip=1,
            repeat_action_probability=0.0,
        )
    env = gym.wrappers.AtariPreprocessing(
        env,
        grayscale_obs=True,
        scale_obs=False,
        frame_skip=args.frame_skip,
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    env.action_space.seed(args.random_seed)
    try:
        fire_action = env.unwrapped.get_action_meanings().index("FIRE")
    except (AttributeError, ValueError):
        fire_action = 1

    def reset_and_fire(seed=None):
        while True:
            state, info = env.reset(seed=seed)
            seed = None
            state, _, terminated, truncated, info = env.step(fire_action)
            if not (terminated or truncated):
                return state, info

    state, info = reset_and_fire(seed=args.random_seed)
    lives = info.get("lives")

    model = DDQN(
        state_dim=state_dim,
        action_dim=action_dim,
        depth=args.depth,
        W=args.W,
    )
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
    )
    target_model = DDQN(
        state_dim=state_dim,
        action_dim=action_dim,
        depth=args.depth,
        W=args.W,
    )
    target_model = target_model.to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()

    stack_size = env.observation_space.shape[0]
    replay_frame_capacity = args.buffer_size + stack_size + 1
    replay_frames = np.empty(
        (replay_frame_capacity, *env.observation_space.shape[1:]),
        dtype=np.uint8,
    )
    replay_actions = np.empty(args.buffer_size, dtype=np.int64)
    replay_rewards = np.empty(args.buffer_size, dtype=np.float32)
    replay_terminations = np.empty(args.buffer_size, dtype=np.bool_)
    replay_truncations = np.empty(args.buffer_size, dtype=np.bool_)
    replay_episode_starts = np.empty(args.buffer_size, dtype=np.bool_)
    replay_truncated_next_frames: dict[int, np.ndarray] = {}
    replay_total_added = 0
    replay_size = 0
    episode_return = 0.0
    episode_returns = deque(maxlen=100)
    episode_start = True
    exploration_steps = max(
        int(args.n_steps * args.exploration_rate),
        1,
    )
    checkpoint_dir = args.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    pbar = tqdm(range(args.n_steps), desc="Training", unit="step")

    for step in pbar:
        progress = min(max(step / exploration_steps, 0.0), 1.0)
        epsilon = args.exploration_initial_eps + progress * (
            args.exploration_final_eps - args.exploration_initial_eps
        )

        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                state_input = torch.as_tensor(
                    np.asarray(state),
                    dtype=torch.uint8,
                    device=device,
                )
                action = int(model(state_input).argmax().item())

        next_state, reward, terminated, truncated, info = env.step(action)
        current_lives = info.get("lives")

        life_lost = (
            lives is not None
            and current_lives is not None
            and current_lives < lives
        )
        if life_lost and not (terminated or truncated):
            next_state, fire_reward, terminated, truncated, info = env.step(
                fire_action
            )
            reward += fire_reward
            current_lives = info.get("lives", current_lives)
        if current_lives is not None:
            lives = current_lives
        sequence = replay_total_added
        replay_frames[sequence % replay_frame_capacity] = state[-1]
        replay_frames[(sequence + 1) % replay_frame_capacity] = next_state[-1]
        replay_slot = sequence % args.buffer_size
        replay_actions[replay_slot] = action
        replay_rewards[replay_slot] = reward
        replay_terminations[replay_slot] = terminated or life_lost
        replay_truncations[replay_slot] = truncated
        if truncated:
            replay_truncated_next_frames[replay_slot] = np.asarray(
                next_state[-1]
            ).copy()
        else:
            replay_truncated_next_frames.pop(replay_slot, None)
        replay_episode_starts[replay_slot] = episode_start
        replay_total_added += 1
        replay_size = min(replay_size + 1, args.buffer_size)
        episode_return += reward
        state = next_state
        episode_start = False

        if (
            step + 1 >= args.learning_starts
            and (step + 1) % args.train_frequency == 0
            and replay_size >= args.batch_size
        ):
            for _ in range(args.gradient_steps):
                oldest = max(
                    0,
                    replay_total_added - args.buffer_size + stack_size - 1,
                )
                sampled_sequences = np.random.randint(
                    oldest,
                    replay_total_added,
                    size=args.batch_size,
                )
                sampled_slots = sampled_sequences % args.buffer_size
                terminations = replay_terminations[sampled_slots].copy()
                truncations = replay_truncations[sampled_slots].copy()
                state_sequences = np.concatenate(
                    (sampled_sequences, sampled_sequences + 1)
                )
                frame_sequences = np.maximum(
                    state_sequences[:, None] + np.arange(-stack_size + 1, 1),
                    0,
                )
                frame_slots = frame_sequences % replay_frame_capacity
                states_and_next = replay_frames[frame_slots].copy()
                episode_starts = np.zeros(
                    frame_sequences.shape,
                    dtype=np.bool_,
                )
                valid_frames = frame_sequences < replay_total_added
                episode_starts[valid_frames] = replay_episode_starts[
                    frame_sequences[valid_frames] % args.buffer_size
                ]
                episode_starts[frame_sequences == 0] = True
                for position in range(stack_size - 1, 0, -1):
                    at_episode_start = episode_starts[:, position]
                    states_and_next[at_episode_start, :position] = (
                        states_and_next[
                            at_episode_start,
                            position: position + 1,
                        ]
                    )
                states = states_and_next[: args.batch_size]
                next_states = states_and_next[args.batch_size :]
                for batch_index in np.flatnonzero(truncations):
                    next_states[batch_index, :-1] = states[batch_index, 1:]
                    next_states[batch_index, -1] = replay_truncated_next_frames[
                        int(sampled_slots[batch_index])
                    ]
                next_states[terminations] = states[terminations]
                actions = replay_actions[sampled_slots].copy()

                rewards = np.sign(replay_rewards[sampled_slots])
                states_input = torch.as_tensor(
                    states,
                    dtype=torch.uint8,
                    device=device,
                )
                next_states_input = torch.as_tensor(
                    next_states,
                    dtype=torch.uint8,
                    device=device,
                )
                actions_tensor = torch.tensor(
                    actions, dtype=torch.long, device=device
                ).unsqueeze(1)
                rewards_tensor = torch.tensor(
                    rewards, dtype=torch.float32, device=device
                )
                terminations_tensor = torch.tensor(
                    terminations, dtype=torch.float32, device=device
                )

                q_all = model(states_input)
                current_q_values = q_all.gather(1, actions_tensor).squeeze(1)
                with torch.no_grad():
                    next_actions = model(next_states_input).argmax(
                        dim=1,
                        keepdim=True,
                    )
                    next_q_values = target_model(next_states_input).gather(
                        1,
                        next_actions,
                    ).squeeze(1)
                    target_q_values = rewards_tensor + args.gamma * (
                        1 - terminations_tensor
                    ) * next_q_values

                loss = F.smooth_l1_loss(current_q_values, target_q_values)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=args.gradient_clip_norm,
                )
                optimizer.step()

        if (step + 1) % args.target_update_frequency == 0:
            target_model.load_state_dict(model.state_dict())
            target_model.eval()

        if terminated or truncated:
            episode_returns.append(episode_return)
            state, info = reset_and_fire()
            lives = info.get("lives")
            episode_start = True
            episode_return = 0.0

        average_return = (
            sum(episode_returns) / len(episode_returns)
            if episode_returns
            else 0.0
        )
        pbar.set_postfix({
            "epsilon": f"{epsilon:.3f}",
            "train_reward": f"{average_return:.2f}",
        })
    env.close()

    torch.save(
        {
            "ddqn": model.state_dict(),
            "environment": args.environment,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "W": args.W,
            "depth": args.depth,
        },
        os.path.join(
            checkpoint_dir,
            f"{args.environment}_{args.n_steps}.pth",
        ),
    )

if __name__ == "__main__":
    main()
