# Vehicle Control Module Interface

## 模块说明

控制模块负责接收决策模块发送的控制命令（VehicleCommand），经过安全检查和控制计算后，输出车辆控制参数（VehicleControl）。

---

# 输入接口

## VehicleCommand

```python
VehicleCommand(
    action: Action,
    target_speed: float
)
```

### 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| action | Action | 车辆动作 |
| target_speed | float | 目标速度（km/h） |

---

# Action

目前支持：

| Action | 说明 |
|---------|------|
| FORWARD | 前进 |
| LEFT | 左转 |
| RIGHT | 右转 |
| STOP | 停车 |
| EMERGENCY_STOP | 紧急停车 |

---

# 输出接口

## VehicleControl

```python
VehicleControl(
    throttle: float,
    brake: float,
    steer: float
)
```

### 字段说明

| 字段 | 范围 | 说明 |
|------|------|------|
| throttle | 0.0 ~ 1.0 | 油门 |
| brake | 0.0 ~ 1.0 | 刹车 |
| steer | -1.0 ~ 1.0 | 转向 |

---

# 当前流程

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
```

---

# 说明

当前接口为 V1.0。

待团队接口会议结束后，将根据最终接口进行调整。