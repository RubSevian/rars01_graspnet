# GraspNet в полном комплексе Jetson

Актуальный путь установки и запуска — основной sim2real, ROS 2 Jazzy,
Python 3.12. Отдельный рецепт сборки всего стека в этом сабмодуле не поддерживается.

1. [INSTALL: зависимости, venv и полная сборка](../../docs/installation/INSTALL.md).
2. [DEPLOYMENT: пути, serial, калибровки и службы](../../docs/installation/DEPLOYMENT.md).
3. [Запуск и остановка](../../README_START.md).
4. [Офлайн-диагностика](../../docs/operations/DIAGNOSTICS.md).

Файлы этого модуля: config/jetson_orin_nano.yaml — параметры восприятия/миссии;
config/default.yaml — база SDK/руки; models — закреплённые модели.
Нативный venv находится в .venvs/perception основного checkout, SDK собирается
общим scripts/build_full_stack.sh. Изменять ограничения движения Go2 нужно
в общем commissioning YAML, а не в параметрах standalone grasp.py.

При запуске full_navigation_mission восприятие и owner запускаются самим
комплексом; отдельные камера/SDK/скрипт grasp.py не требуются.
Проверить веса из корня sim2real: `python3 tools/environment/verify_artifacts.py`.

[Прежний standalone рецепт](docs/history/README_JETSON_ORIN_NANO_before_20261206.md)
сохранён для истории. Не повторять из него создание swap, переустановку окружения
или запуск руки перед обычной миссией.
