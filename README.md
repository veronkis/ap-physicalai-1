# PandaPickCube · Лабораторная работа № 2

Исследование настроек обучения PPO для манипулятора Franka Emika Panda в MuJoCo.

## Запуск среды и обучения

Выполните из Bash (например, в WSL) с доступом к Docker:

```bash
./scripts/run_container.sh        # автоматический выбор GPU или CPU
./scripts/run_container.sh --cpu  # принудительно CPU
./scripts/run_container.sh --gpu  # принудительно NVIDIA GPU
```

Для GPU нужны драйвер NVIDIA и NVIDIA Container Toolkit. Графический интерфейс
доступен через [noVNC](http://localhost:6080/vnc.html). Для запуска вне контейнера
в Google Colab предусмотрен [ноутбук базового обучения](train.ipynb).

В терминале контейнера:

```bash
python3 panda_teleop.py
python3 train.py --exp_name lr2_baseline
python3 train.py --exp_name lr2_envs_2048 --num_envs 2048
python3 train.py --exp_name lr2_trial --num_envs 2048 --max_iters 500
python3 train.py --exp_name lr2_gripper --reward_scale gripper_box=8
python3 train.py --exp_name lr2_box_strong --reward_scale box_target=40
python3 train.py --exp_name lr2_qpos_strong --reward_scale robot_target_qpos=30
python3 train.py --exp_name lr2_box_zero --reward_scale box_target=0
```

Для сравнения с `lr2_baseline` используйте тот же тип устройства и одинаковое
число итераций. Сравните итоговые чекпоинты на десяти эпизодах при одинаковом
`--seed`, отдельно записывая захваты и доставки.

| Настройка | Значение по умолчанию | Как изменить |
| --- | --- | --- |
| Число параллельных сред | 4096 на CUDA, 64 на CPU/MPS | `--num_envs 2048` |
| Число итераций PPO | 1001 | `--max_iters 500` |
| Начальная скорость обучения PPO | 0.001 | `--learning_rate 0.0005` |
| Вес сближения захвата с кубом | 4.0 в Playground 0.1.0 | `--reward_scale gripper_box=8` |

Флаг `--reward_scale` можно повторить для разных компонент. В каталоге
`logs/<имя запуска>/` сохраняются чекпоинты, параметры PPO в `config.json` и
настройки запуска, включая фактические веса награды, в `run_settings.json`.
При продолжении обучения через `--resume` параметры среды задаются флагами
текущего запуска.

## Проверка обученной политики

Для примера используется модель, обученная в запуске `lr2_baseline`.
Чтобы повторить проверку чекпоинта из ЛР1, укажите путь
`logs/my_first_run/model_1000.pt` к своему файлу. Чекпоинты хранятся локально.

```bash
CHECKPOINT=logs/lr2_baseline/model_1000.pt
python3 inference.py --checkpoint "$CHECKPOINT" --episodes 10 --record logs/lr2_baseline/nominal.mp4
python3 inference.py --checkpoint "$CHECKPOINT" --episodes 10 --cube_x 0.44 --cube_y 0.22 --record logs/lr2_baseline/offset.mp4
python3 inference.py --checkpoint "$CHECKPOINT" --episodes 10 --obs_noise 0.024 --record logs/lr2_baseline/noise.mp4
```

Для каждой проверки используйте один и тот же чекпоинт и базовые аргументы
`--episodes 10`. Начальное значение генератора по умолчанию равно `42`.

| Проверка | Аргументы инференса |
| --- | --- |
| Номинальные условия | По умолчанию |
| Смещение, попытка 1 | `--cube_x 0.20 --cube_y 0.10` |
| Смещение, попытка 2 | `--cube_x 0.35 --cube_y 0.18` |
| Смещение, попытка 3 | `--cube_x 0.50 --cube_y 0.26` |
| Смещение, итог | `--cube_x 0.44 --cube_y 0.22` |
| Шум, попытка 1 | `--obs_noise 0.06` |
| Шум, попытка 2 | `--obs_noise 0.035` |
| Шум, итог | `--obs_noise 0.024` |

Скрипт `inference.py` выводит число эпизодов, в которых высота куба превысила
0,20 м. Показатель `success rate` учитывает эпизоды, где расстояние от куба
до цели в конце меньше 0,05 м. Средняя награда при инференсе рассчитывается
с весами среды по умолчанию и выводится отдельно от метрик обучения.

## Проверка кода

В контейнере тесты запускаются командой `python3 -m pytest -q`.
В набор входит короткий запуск обучения. Контейнер останавливается командой
`./scripts/kill_container.sh` из терминала хоста.
