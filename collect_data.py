import os
import tqdm
import random
import numpy as np
from pathlib import Path

from gymnasium.spaces import MultiDiscrete
from gymnasium.wrappers import TransformObservation, TransformAction, TransformReward
from minigrid.wrappers import RGBImgObsWrapper
from minari import DataCollector

from multigrid.envs import EmptyEnv
from collect_data_wrapper import FlattenTerminationTruncation


image_size = 128
grid_size = 8
max_episode_steps = 100
minari_root = "/scratch/cluster/zzwang_new/flam_data/multigrid"

for num_agents in [4]:
    for data_version in [0, 1, 2]:

        if data_version == 0:               # train: 1M
            num_total_steps = 1000000
        elif data_version == 1:             # valid: 10k
            num_total_steps = 10000
        elif data_version == 2:             # eval: 10k
            num_total_steps = 10000
        else:
            raise ValueError(f"Invalid data version: {data_version}")

        dataset_id = f"joint-agent_{num_agents}-v{data_version}"

        if (Path(minari_root) / dataset_id).exists():
            continue

        seed = data_version
        random.seed(seed)
        np.random.seed(seed)

        os.environ["MINARI_DATASETS_PATH"] = minari_root

        env = EmptyEnv(
            size=grid_size,
            agents=num_agents,
            max_steps=max_episode_steps,
            agent_start_pos=None,
            render_mode='rgb_array',
            allow_agent_overlap=False,
            success_termination_mode="all",
        )

        # add rgb of the full grid to the observation space
        assert image_size % grid_size == 0
        env = RGBImgObsWrapper(env, tile_size=image_size // grid_size)

        # only keep the rgb observation
        env = TransformObservation(env, lambda obs: obs['image'], observation_space=env.observation_space['image'])

        # convert action space from dict[int, int] to action dict[str, int]
        env = TransformAction(
            env,
            lambda act: {i: int(v) for i, v in enumerate(act)},
            action_space=MultiDiscrete([env.action_space[0].n for _ in range(num_agents)]),
        )

        # convert reward from dict[int, float] to sum of all rewards
        env = TransformReward(env, lambda rew: sum(rew.values()))

        # always overwrite truncation and termination to False, will use env.is_done() instead
        # overwrite spec to None
        env = FlattenTerminationTruncation(env)

        env = DataCollector(env, record_infos=True)
        unwrapped_env = env.unwrapped

        dataset = None
        all_data_saved = False

        num_steps = 0
        num_episodes = 0
        pbar = tqdm.tqdm(total=num_total_steps)
        while num_steps < num_total_steps:
            env.reset()
            while True:
                # this is where you would insert your policy / policies
                actions = env.action_space.sample()
                actions[1]= actions[0].copy()  # make agent 1 take the same action as agent 0
                observations, rewards, terminations, truncations, infos = env.step(actions)

                num_steps += 1
                pbar.update(1)

                if unwrapped_env.is_done():
                    num_episodes += 1
                    all_data_saved = False
                    break

            if num_episodes % 10000 == 0:
                if dataset is None:
                    dataset = env.create_dataset(
                        dataset_id=dataset_id,
                        algorithm_name="Random-Policy",
                        code_permalink="https://github.com/Farama-Foundation/Minari",
                        author="Farama",
                        author_email="contact@farama.org"
                    )
                else:
                    env.add_to_dataset(dataset)
                all_data_saved = True

        if not all_data_saved:
            # Make sure to save the last batch of data
            if dataset is None:
                dataset = env.create_dataset(
                    dataset_id=dataset_id,
                    algorithm_name="Random-Policy",
                    code_permalink="https://github.com/Farama-Foundation/Minari",
                    author="Farama",
                    author_email="contact@farama.org"
                )
            else:
                env.add_to_dataset(dataset)

        env.close()
