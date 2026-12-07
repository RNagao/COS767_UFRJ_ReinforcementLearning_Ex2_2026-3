# Exercício 2: DQN no Atari Breakout

O enunciado está em `enunciado/enunciado.pdf`.

## Instalação

```bash
uv sync
```

## O que é fornecido

- `breakout_dqn/env.py`: `make_env(kind)`, o `ALE/Breakout-v5` com `FIRE` automático no início
  do episódio e após cada vida perdida, e `info["life_lost"]` no passo em que uma vida é perdida.
  `kind="compact"` devolve o vetor do espaço reduzido; `kind="raw"`, a imagem RGB 210×160×3.
- `breakout_dqn/features.py`: `CompactParser`, que extrai da imagem a posição e a velocidade da
  bola, a posição da barra e os bits dos tijolos (114 posições).

## O que implementar

- O pré-processamento do espaço bruto (tons de cinza, redimensionamento, pilha de 4 imagens).
- `breakout_dqn/dqn.py`: `ReplayBuffer`, `MLPQNetwork`, `CNNQNetwork` e `train`.

## Exemplo

```python
from breakout_dqn.env import make_env

env = make_env("compact", seed=0)       # ou "raw" para as imagens RGB
obs, info = env.reset(seed=0)           # obs: vetor de 114 posições
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["life_lost"]                       # True no passo em que uma vida foi perdida
```
