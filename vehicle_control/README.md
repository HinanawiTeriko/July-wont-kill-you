# Vehicle Control Module

> AI 自动驾驶竞赛 —— 控制模块（Vehicle Control Module）

负责将决策模块输出的高层控制命令转换为车辆底层控制参数，并完成车辆控制执行。当前版本支持控制逻辑验证，后续将接入 CARLA 仿真环境。

车辆控制模块（Vehicle Control Module）是自动驾驶系统中的核心组成部分，负责将决策模块生成的高层控制指令转换为车辆底层控制参数，并发送给执行层（CARLA 或真实车辆）。

---

# 项目结构

```text
vehicle_control/
│
├── src/
│   └── control/
│       ├── command.py      # 数据结构定义
│       ├── config.py       # 配置参数
│       ├── controller.py   # 控制器
│       ├── executor.py     # 执行器
│       ├── parser.py       # 测试用文本解析器
│       ├── safety.py       # 安全检查
│       └── interface.py    # 控制模块接口（预留）
│
├── tests/
│   ├── test_controller.py
│   ├── test_parser.py
│   ├── test_interface.py
│   └── test_safety.py
│
├── requirements.txt
└── README.md
```

---

# 模块说明

## command.py

定义控制模块使用的数据结构。

包括：

- Action
- VehicleCommand
- VehicleControl

---

## config.py

存放控制模块所有配置参数。

例如：

- 最大速度
- 默认速度
- 转向角
- 油门范围
- 刹车参数

---

## controller.py

车辆控制器。

负责将 VehicleCommand 转换为 VehicleControl。

主要功能：

- 根据目标速度计算油门
- 根据动作计算方向盘
- 输出车辆控制参数

---

## safety.py

安全检查模块。

负责检查控制命令是否合法。

当前支持：

- 最大速度限制
- 最小速度限制

后续可扩展：

- 转向限制
- 加速度限制
- 紧急制动

---

## executor.py

车辆执行器。

当前版本：

使用 print() 模拟车辆控制。

后续版本：

接入 CARLA 后，将调用：

Vehicle.apply_control()

---

## parser.py

文本解析器。

当前版本仅用于测试。

正式项目中，将根据团队接口修改，或直接由决策模块生成 VehicleCommand。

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
VehicleControl
        │
        ▼
VehicleExecutor
        │
        ▼
CARLA
```

---

# 输入接口

控制模块接收：

```python
VehicleCommand(
    action=Action.LEFT,
    target_speed=30
)
```

字段说明：

| 字段 | 类型 | 说明 |
|------|------|------|
| action | Action | 控制动作 |
| target_speed | float | 目标速度（km/h） |

---

# 输出接口

控制模块输出：

```python
VehicleControl(
    throttle=0.3,
    brake=0.0,
    steer=-0.5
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

运行控制器测试：

```bash
python tests/test_controller.py
```

运行安全检查测试：

```bash
python tests/test_safety.py
```

运行解析器测试：

```bash
python tests/test_parser.py
```

运行接口测试：

```bash
python tests/test_interface.py
```

---

# 当前开发进度

- [x] 数据结构设计
- [x] 控制器实现
- [x] 安全检查
- [x] 执行器（模拟）
- [x] 控制模块测试
- [x] 项目结构整理
- [ ] 团队接口联调
- [ ] CARLA 接入
- [ ] PID 控制优化

---

# 后续计划

1. 与决策模块完成接口联调
2. 接入 CARLA 仿真环境
3. 优化车辆控制算法
4. 增加更多安全检查策略
5. 可以优化的方向：
PID 控制

动态油门

动态转向

速度保持

巡航

自动减速
---

# 作者

AI Competition Team

Vehicle Control Group