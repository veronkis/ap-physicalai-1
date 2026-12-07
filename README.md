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
python3 train.py --exp_name lr2_box_strong --reward_scale box_target=40
python3 train.py --exp_name lr2_qpos_strong --reward_scale robot_target_qpos=30
python3 train.py --exp_name lr2_box_zero --reward_scale box_target=0
```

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

Команды ниже используют один и тот же чекпоинт. Укажите его фактический путь.

```bash
CHECKPOINT=logs/lr2_baseline/model_1000.pt
python3 inference.py --checkpoint "$CHECKPOINT" --episodes 10 --record logs/lr2_baseline/nominal.mp4
python3 inference.py --checkpoint "$CHECKPOINT" --episodes 10 --cube_x 0.44 --cube_y 0.22 --record logs/lr2_baseline/offset.mp4
python3 inference.py --checkpoint "$CHECKPOINT" --episodes 10 --obs_noise 0.024 --record logs/lr2_baseline/noise.mp4
```

В консоли `inference.py` показатель захвата соответствует подъёму куба выше
0,20 м, а `success rate` — расстоянию до цели менее 0,05 м в конце эпизода.
Средняя награда при проверке рассчитывается с весами среды по умолчанию.

## Проверка кода

В контейнере тесты запускаются командой `python3 -m pytest -q`.
В набор входит короткий запуск обучения. Контейнер останавливается командой
`./scripts/kill_container.sh` из терминала хоста.
