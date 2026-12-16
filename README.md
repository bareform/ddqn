# Double Deep Q-Learning Networks

DDQN (Double Deep Q-Learning Networks) is a method to learn optimal action-selection policies directly from high-dimensional sensory inputs.

## Installation

```console
git clone https://github.com/bareform/dependencies.git
conda update -n base -c defaults conda
conda env create -f dependencies/environment.yml
conda activate bareform

git clone https://github.com/bareform/ddqn.git
cd ddqn
```

<details>
  <summary> Dependencies (click to expand) </summary>
  
  ## Dependencies
  - Python 3.10
  - ale-py
  - gymnasium
  - numpy
  - torch

</details>

## Quick Start

To train a `Breakout-v5` DDQN:

```
python3 -m utils.trainer --config="./configs/breakout-v5.toml"
```

After training for 10000000 steps, you can find results similiar to the gif at `./assets/breakout-v5/breakout-v5.gif`:

<img src="assets/breakout-v5/breakout-v5.gif" width="512" alt="breakout">

To train a `Pong-v5` DDQN:

```
python3 -m utils.trainer --config="./configs/pong-v5.toml"
```

After training for 2000000 steps, you can find results similiar to the gif at `./assets/pong-v5/pong-v5.gif`:

<img src="assets/pong-v5/pong-v5.gif" width="512" alt="pong">

To train a `SpaceInvaders-v5` DDQN:

```
python3 -m utils.trainer --config="./configs/spaceinvaders-v5.toml"
```

After training for 10000000 steps, you can find results similiar to the gif at `./assets/spaceinvaders-v5/spaceinvaders-v5.gif`:

<img src="assets/spaceinvaders-v5/spaceinvaders-v5.gif" width="512" alt="spaceinvaders">

To train a `Boxing-v5` DDQN:

```
python3 -m utils.trainer --config="./configs/boxing-v5.toml"
```

After training for 10000000 steps, you can find results similiar to the gif at `./assets/boxing-v5/boxing-v5.gif`:

<img src="assets/boxing-v5/boxing-v5.gif" width="512" alt="boxing">

You can download the pre-trained models [here](https://huggingface.co/luethan2025/ddqn) and use the provided Jupyter Notebook `inference.ipynb` to visualize the agents.

## Method

[Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461)

Hado van Hasselt, Arthur Guez, David Silver

DeepMind

> The popular Q-learning algorithm is known to overestimate action values under certain conditions. It was not previously known whether, in practice, such overestimations are common, whether they harm performance, and whether they can generally be prevented. In this paper, we answer all these questions affirmatively. In particular, we first show that the recent DQN algorithm, which combines Q-learning with a deep neural network, suffers from substantial overestimations in some games in the Atari 2600 domain. We then show that the idea behind the Double Q-learning algorithm, which was introduced in a tabular setting, can be generalized to work with large-scale function approximation. We propose a specific adaptation to the DQN algorithm and show that the resulting algorithm not only reduces the observed overestimations, as hypothesized, but that this also leads to much better performance on several games.  

## Citation

The original paper can be found at:
```
@misc{vanhasselt2015ddqn,
    title={Deep Reinforcement Learning with Double Q-learning},
    author={Hado van Hasselt and Arthur Guez and David Silver},
    year={2015},
    eprint={1509.06461},
    archivePrefix={arXiv},
    primaryClass={cs.LG}
}
```
