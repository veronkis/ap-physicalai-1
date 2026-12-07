# Physical AI · PandaPickCube

Обучение манипулятора Franka Panda захвату и перемещению куба в симуляции MuJoCo. Проект объединяет практику работы с симулятором, обучение политики методом PPO и эксперименты с её устойчивостью к изменению условий.

## Основа проекта

- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) — среда `PandaPickCube` и инструменты для обучения в симуляции.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl) — реализация обучения политики с подкреплением; в проекте используется PPO.
- [MuJoCo](https://github.com/google-deepmind/mujoco) — физический симулятор.

Скрипт инференса рассчитывает награду, число захватов и долю успешных эпизодов: захватом считается подъём куба выше 0,2 м, успехом — расстояние от куба до цели в конце эпизода менее 0,05 м.

## Запуск

Для запуска нужен Docker. Скрипт автоматически выбирает GPU- или CPU-образ; для GPU необходимы NVIDIA GPU, драйвер и NVIDIA Container Toolkit.

```bash
./scripts/run_container.sh        # автоматический выбор
./scripts/run_container.sh --cpu  # принудительно CPU
./scripts/run_container.sh --gpu  # принудительно NVIDIA GPU
```

Скрипт собирает образ при необходимости, запускает контейнер и открывает в нём терминал. Визуализация доступна через [noVNC](http://localhost:6080/vnc.html). Для удалённой машины потребуется SSH-туннель к порту 6080. Обучение на CPU может быть медленным; альтернатива — GPU-машина или [train.ipynb](train.ipynb) в Google Colab.

В терминале контейнера:

```bash
# Обучение; результаты сохраняются в logs/my_run/
python3 train.py --exp_name my_run --max_iters 1001

# Просмотр обученной политики через noVNC
python3 inference.py --checkpoint logs/my_run/model_1000.pt

# Запись видео и проверка устойчивости к шуму наблюдений
python3 inference.py --checkpoint logs/my_run/model_1000.pt \
  --episodes 10 --obs_noise 0.05 --record logs/my_run/noise.mp4
```

Число параллельных сред выбирается автоматически: 4096 для CUDA и 64 для CPU/MPS. Его можно задать вручную флагом `--num_envs`.

Тесты в контейнере запускаются командой `python3 -m pytest -q`; тест обучения выполняет короткий тренировочный запуск и может занять время.

Чекпоинты моделей не включены в репозиторий: для инференса сначала обучите модель или предоставьте собственный файл `model_N.pt`. Положение куба при инференсе можно задать флагами `--cube_x` и `--cube_y`; без них используется положение, выбранное средой. Для остановки контейнера предусмотрен `./scripts/kill_container.sh`.

## Структура

| Путь | Назначение |
| --- | --- |
| [config.py](config.py) | Общая конфигурация среды и сетей политики и критика. |
| [train.py](train.py) · [train.ipynb](train.ipynb) | Обучение в контейнере и вариант для Colab. |
| [inference.py](inference.py) | Просмотр, запись видео и оценка политики. |
| [environment/](environment/) · [scripts/](scripts/) | Docker-образы и управление контейнером. |
| [educational_outcomes.md](educational_outcomes.md) | Образовательные результаты практики. |
| [tests/](tests/) | Тесты среды и обучения. |
