# 🚗 智能驾驶大模型比赛 · 接口文档

| 项目 | 内容 |
| :--- | :--- |
| 文档版本 | **V1.0** |
| 更新日期 | 2026-07-12 |
| 维护人 | [] |
| 适用阶段 | 基础赛道 · 全链路联调 |

---

## 📋 一、接口速查总览

| 接口 | 路径 | 谁调用谁 | 必须多快 |
| :--- | :--- | :--- | :--- |
| **API-001** 指令解析 | POST /api/v1/parse | 决策模块 → 解析模块 | **≤ 50ms** |
| **API-002** 多模态决策 | POST /api/v1/decide | 控制模块 → 决策模块 | **≤ 150ms**（端到端） |
| **API-003** 车辆控制 | POST /api/v1/control | CARLA → 控制模块 | **≤ 50ms** |

> ⚠️ **统一规范**：所有接口使用 `application/json`，成功返回 `code=0`，失败返回非 0 错误码。

---

## 🧱 二、公共数据块

### 车辆状态（VehicleState）

```json
{
  "speed": 55.0,
  "steering_angle": 0.0,
  "acceleration": 0.0,
  "position": { "x": 100.5, "y": 200.3, "z": 0.0 },
  "yaw": 0.0,
  "timestamp": 1720771200000
}
```

### 感知数据（PerceptionData）

```json
{
  "front_camera": "base64...",
  "left_camera": "base64...",
  "right_camera": "base64...",
  "objects": [
    { "type": "pedestrian", "x": 10.0, "y": 2.0, "vx": 0, "vy": 0 }
  ]
}
```

---

## 📍 三、API-001：指令解析接口

| 属性 | 内容 |
| :--- | :--- |
| 路径 | POST /api/v1/parse |
| 功能 | 将自然语言指令解析为结构化 JSON |
| 性能 | ≤ 50ms，准确率 ≥ 95% |

### 请求示例

```json
{
  "instruction": "前方300米路口右转",
  "timestamp": 1720771200000,
  "scene_id": "scene_01"
}
```

### 成功返回示例

```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "action_type": "turn",
    "action_value": {
      "direction": "right",
      "angle": 30,
      "distance": 300
    },
    "confidence": 0.97,
    "parse_time_ms": 32.5
  }
}
```

### 不同指令的 action_value 结构

| 你说的话 | action_type | action_value |
| :--- | :--- | :--- |
| “提速至60” | accelerate | `{"target_speed": 60, "unit": "km/h"}` |
| “减速到40” | decelerate | `{"target_speed": 40, "unit": "km/h"}` |
| “向左变道” | lane_change | `{"direction": "left"}` |
| “前方危险快刹车” | emergency | `{"action": "brake", "reason": "danger"}` |
📌 支持的 action_type 枚举：turn、accelerate、decelerate、lane_change、emergency、follow_lane、stop、start。超出以上枚举值，解析模块应返回错误码 1005。

### 错误返回示例

```json
{
  "code": 1002,
  "msg": "Unsupported instruction format"
}
```

### 错误码速查表

| 错误码 | 含义 | 测试方法 |
| :--- | :--- | :--- |
| 1001 | 指令为空 | 传入 `""` 或 `null` |
| 1002 | 指令乱码/超长（>200字） | 传乱码或 201 个字符 |
| 1003 | 解析超时（>50ms） | 高并发压测 |
| 1004 | 场景 ID 不存在 | 传入 `"scene_99"` |

### 测试速查卡

| 用例 | 输入 | 期望结果 |
| :--- | :--- | :--- |
| 正常-单步 | `"右转"` | `action_type=turn`，confidence ≥ 0.95 |
| 正常-组合 | `"绕开行人后向左变道"` | 解析出避让 + 变道两个动作 |
| 边界-空指令 | `""` | 返回 1001 |
| 边界-超长 | 201 个中文字 | 返回 1002 |
| 性能 | 连续发 50 条 | 平均耗时 ≤ 50ms |

---

## 📍 四、API-002：多模态决策接口

| 属性 | 内容 |
| :--- | :--- |
| 路径 | POST /api/v1/decide |
| 功能 | 融合视觉 + 指令 + 车辆状态，输出决策动作 |
| 性能 | ≤ 150ms（端到端），语义对齐精度 ≥ 98% |

### 请求示例

```json
{
  "parsed_instruction": {
    "action_type": "turn",
    "action_value": { "direction": "right", "angle": 30, "distance": 300 },
    "confidence": 0.97
  },
  "vehicle_state": {
    "speed": 55.0,
    "steering_angle": 0.0,
    "position": { "x": 100.5, "y": 200.3, "z": 0.0 }
  },
  "perception_data": {
    "front_camera": "base64_encoded_string...",
    "objects": [ { "type": "pedestrian", "x": 10.0, "y": 2.0 } ]
  },
  "scene_id": "scene_01"
}
```

### 成功返回示例

```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "decision_action": "turn_right",
    "decision_params": {
      "steering_angle": 25.0,
      "target_speed": 45.0
    },
    "trajectory": [
      { "x": 101.0, "y": 201.0 },
      { "x": 102.0, "y": 202.0 }
    ],
    "end_to_end_latency_ms": 128.7
  }
}
```
📌 端到端延时定义：从 API-001 收到指令的 timestamp 开始，到 API-002 返回决策结果为止的总耗时。各模块返回的 *_latency_ms 为各自内部处理耗时，供分解分析使用。
### 错误码速查表

| 错误码 | 含义 | 测试方法 |
| :--- | :--- | :--- |
| 2001 | 图像数据无效（空 base64） | 传入空字符串 |
| 2002 | 车辆状态缺失或超范围 | 把 `speed` 改成 `-10` |

---

## 📍 五、API-003：车辆控制接口

| 属性 | 内容 |
| :--- | :--- |
| 路径 | POST /api/v1/control |
| 功能 | 将决策动作转为 CARLA 控制信号 |
| 性能 | ≤ 50ms |

### 请求示例

```json
{
  "decision_action": "turn_right",
  "decision_params": {
    "steering_angle": 25.0,
    "target_speed": 45.0
  },
  "current_vehicle_state": {
    "speed": 55.0,
    "steering_angle": 0.0
  }
}
```

### 成功返回示例

```json
{
  "code": 0,
  "msg": "success",
  "data": {
    "throttle": 0.35,
    "brake": 0.0,
    "steer": 0.62,
    "control_latency_ms": 18.3
  }
}
```

### 错误码速查表

| 错误码 | 含义 | 测试方法 |
| :--- | :--- | :--- |
| 3001 | 控制指令超范围 | 传入 `"throttle": 1.5` |
| 3002 | 控制转换超时（>50ms） | 压测观察 |

---

## 🔗 六、数据流向图

[你说话] "右转"
    ↓ (API-001)
[指令解析] → 返回 {"action_type":"turn", ...}
    ↓ (API-002，带上图像 + 车速)
[多模态决策] → 返回 {"decision_action":"turn_right", "steering_angle": 25}
    ↓ (API-003)
[车辆控制] → 返回 {"throttle": 0.35, "steer": 0.62}
    ↓
[CARLA 仿真] → 车子真的右转了 🚗💨


---

## 📝 七、版本变更记录

| 版本 | 日期 | 修改人 | 修改内容 |
| :--- | :--- | :--- | :--- |
| V1.0 | 2026-07-12 | [你的名字] | 创建初版，三个接口定稿 |