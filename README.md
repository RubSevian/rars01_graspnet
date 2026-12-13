# RARS01 GraspNet в комплексе Go2

Модуль восприятия, захвата и eye-in-hand калибровки дипломного проекта
Go2 + RARS01. Установка и запуск выполняются из основного workspace `sim2real`:

- [Установка и сборка комплекса](../../docs/installation/INSTALL.md).
- [Пути, serial, калибровки и службы](../../docs/installation/DEPLOYMENT.md).
- [Запуск и остановка миссии](../../README_START.md).
- [Диагностика](../../docs/operations/DIAGNOSTICS.md).

В полной миссии камера, восприятие и владелец SDK запускаются самим комплексом.
Отдельные диагностические сценарии выполняются после завершения миссии:
камера и serial должны иметь одного владельца.

## Рабочий контур

- RARS01: шесть суставов руки в POS/VEL и гриппер в MIT через RARS SDK.
- Orbbec Gemini 336: RGB-D с аппаратным D2C или программным AlignFilter.
- YOLOE и GraspNet либо центральный захват по маске.
- Локальные FK/IK, SE(3)-траектории и проверка достижения цели по feedback.
- Eye-in-hand калибровка камеры относительно `End_link` по ArUco.

Для кинематики используется `rars01_control.urdf` с корнем `base_link`.
Полная модель `rars01.urdf` начинается с `arm_mount_link` и используется
в составе модели комплекса. Геометрия гриппера описана в [GRIPPER.md](GRIPPER.md),
ограничения отдельного сценария руки — в [GO2_COLLISION_PLAN.md](GO2_COLLISION_PLAN.md).

## Структура

```text
calibration/                       eye-in-hand калибровка и ArUco
config/default.yaml                параметры руки, камеры и захвата
config/jetson_orin_nano.yaml        параметры восприятия и миссии
config/calibration/                intrinsics и hand-eye матрица
drivers/camera/                    RGB-D драйверы
drivers/robot/                     RARS SDK transport, feedback и гриппер
rars01_graspnet/pinocchio_math.py   локальные FK/IK и SE(3)-траектории
rars01_graspnet/pose_controller.py контроллер POS/VEL и возврат Home
scripts/grasp.py                   отдельная утилита захвата
scripts/collect_handeye_eih.py      автоматическая eye-in-hand калибровка
scripts/check_gripper_linkage.py    проверка геометрии и привода гриппера
models/                           закреплённые веса моделей
patches/                          закреплённые патчи GraspNet
tests/                            офлайн-проверки
```

`scripts/main.py` перенаправляет в поддерживаемый `scripts/grasp.py`.
Автоматическая калибровка использует 50 исходных Cartesian-поз.

## Зависимости и окружение

Пути полного комплекса выбираются через `config/deployment.local.yaml` основного workspace.
Текущая раскладка:

```text
sim2real/
├── .venvs/perception/
│   ├── venv/                     Python 3.12 и нативные библиотеки
│   └── graspnet-baseline/        закреплённые GraspNet и graspnetAPI
└── repos/
    ├── rars01_graspnet/          этот модуль
    ├── rars_arm_sdk/             SDK и build-python/rars_arm_py
    └── rars01_description/       URDF и meshes
```

FK/IK и управление позой входят в этот модуль. RARS SDK и описание робота
подключены как подмодули `sim2real`. ROS 2, Pinocchio, NumPy, OpenCV,
PyTorch, Ultralytics, GraspNet и Orbbec SDK устанавливаются по общей
инструкции. Отдельное окружение в этом подмодуле не создаётся.

Сборка SDK выполняется общим `scripts/build_full_stack.sh`, подготовка
окружения — `tools/environment/prepare_perception.sh` из корня `sim2real`.
Версии, CUDA-расширения и хеши зафиксированы в основном проекте.

## Офлайн-проверки

Из корня `sim2real`:

```bash
source setup.bash
"$SIM2REAL_PERCEPTION_PYTHON" -m pytest -q repos/rars01_graspnet/tests
python3 tools/environment/verify_artifacts.py
```

Проверка импортов и локальных путей без подключения устройств:

```bash
"$SIM2REAL_PERCEPTION_PYTHON" tools/environment/verify_local_runtime.py
```

## Калибровка камеры

Калибровка — отдельная операция с физическим движением руки. Оператор
завершает миссию, устанавливает руку около нулевых углов и закрепляет ArUco
неподвижно на столе. Из корня `sim2real`:

```bash
(
  source setup.bash
  cd repos/rars01_graspnet
  "$SIM2REAL_PERCEPTION_PYTHON" scripts/collect_handeye_eih.py --robot-backend rars01
)
```

После ввода `START` скрипт обходит калибровочные позы, сохраняет измерения
и возвращает руку Home. Результат находится в
`config/calibration/orbbec_gemini2/hand_eye.npz` этого модуля.
Перед запуском проверяются размер и ID ArUco в `config/default.yaml`.

## Отдельная утилита захвата

`scripts/grasp.py` предназначен для работы с рукой отдельно от полной миссии.
Его `--dry-run` включает моторы и выполняет Home → ready, пропуская только
сам захват. Для основной работы Go2 используется
[запуск миссии](../../README_START.md), а не эта утилита.
