# Vehicle Control Module

> AI 自动驾驶竞赛 —— Vehicle Control Module

车辆控制模块负责将决策模块输出的高层控制指令转换为车辆底层控制参数，并输出标准化控制结果。

当前版本重点实现：

- 控制模块数据结构
- 安全检查
- PID 速度控制算法
- 控制器流程
- 控制模块测试

本模块独立于 CARLA，可单独进行算法开发与测试。

---

# 项目结构

```text
vehicle_control/
│
├── docs/
│   ├── architecture.md
│   ├── development_log.md
│   └── PID优化说明.md
│
├── src/
│   └── control/
│       ├── command.py
│       ├── config.py
│       ├── control_algorithm.py
│       ├── controller.py
│       ├── executor.py
│       ├── parser.py
│       └── safety.py
│
├── tests/
│   ├── test_control.py
│   └── test_pipeline.py
│
├── requirements.txt
└── README.md
```

---

# 模块说明

## command.py

定义控制模块的数据结构。

包括：

- Action
- VehicleCommand
- VehicleControl

---

## config.py

控制模块配置文件。

包括：

- PID 参数
- 油门范围
- 刹车范围
- 转向范围
- 默认控制参数

---

## control_algorithm.py

车辆控制算法。

当前实现：

- PID 速度控制
- 转向控制
- PID 状态重置
- 油门/刹车计算

该模块不依赖 CARLA，可独立测试。

---

## controller.py

车辆控制器。

负责完成：

```
VehicleCommand
        ↓
VehicleControl
```

主要流程：

1. 紧急停车判断
2. 安全检查
3. 调用 PID 控制算法
4. 输出 VehicleControl

---

## safety.py

安全检查模块。

当前支持：

- 最大速度限制
- 最小速度限制

后续可扩展：

- 转向角限制
- 加速度限制
- 更多安全策略

---

## parser.py

测试用解析器。

用于将测试 JSON 转换为 VehicleCommand。

正式联调时，可根据团队接口进行修改或替换。

---

## executor.py

控制结果输出模块。

当前版本：

使用 `print()` 输出 VehicleControl，便于本地调试。

预留后续与执行层对接。

---

# 数据流程

```text
Decision Module
        │
        ▼
VehicleCommand
        │
        ▼
SafetyChecker
        │
        ▼
VehicleController
        │
        ▼
PID Control Algorithm
        │
        ▼
VehicleControl
        │
        ▼
Executor (Debug Output)
```

---

# 输入接口

控制模块输入：

```python
VehicleCommand(
    action=Action.MOVE,
    target_speed=10.0,
    steering_angle=15.0,
    emergency_stop=False,
    priority=50
)
```

字段说明：

| 字段 | 类型 | 说明 |
|------|------|------|
| action | Action | 控制动作 |
| target_speed | float | 目标速度（m/s） |
| current_speed | float | 当前速度（m/s） |
| steering_angle | float | 转向角（°） |
| emergency_stop | bool | 是否紧急停车 |
| priority | int | 指令优先级 |

---

# 输出接口

控制模块输出：

```python
VehicleControl(
    throttle=0.35,
    brake=0.0,
    steer=0.5
)
```

字段说明：

| 字段 | 范围 | 说明 |
|------|------|------|
| throttle | 0~1 | 油门 |
| brake | 0~1 | 刹车 |
| steer | -1~1 | 转向 |

---

# 测试

运行 PID 算法测试：

```bash
python -m tests.test_control
```

运行完整控制流程测试：

```bash
python -m tests.test_pipeline
```

---

# 当前开发进度

- [x] VehicleCommand 数据结构
- [x] VehicleControl 数据结构
- [x] VehicleController
- [x] PID 控制算法
- [x] SafetyChecker
- [x] Parser（测试）
- [x] Executor（调试）
- [x] 控制模块测试
- [x] PID 参数优化

---

# 后续优化方向

- 优化 PID 参数
- 增加动态油门控制
- 增加动态刹车控制
- 提高速度保持稳定性
- 优化转向控制
- 增加更多安全约束
- 根据团队接口完成联调

---

# 作者

AI Competition Team

Vehicle Control Group