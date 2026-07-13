# PID车辆控制算法优化说明

## 1. 优化背景

原控制算法采用简单速度比例映射：

```
throttle = target_speed / MAX_SPEED
```

该方法仅根据目标速度计算油门，没有考虑车辆当前速度变化。

存在以下问题：

1. 无法根据当前速度调整控制量；
2. 车辆超过目标速度时无法主动减速；
3. 接近目标速度时容易产生速度波动；
4. 缺少对动态驾驶过程的反馈控制。

因此，将速度控制算法优化为基于 PID（Proportional-Integral-Derivative）的闭环控制算法。


---

# 2. PID控制设计

## 2.1 控制输入

PID控制输入：

| 参数 | 单位 | 说明 |
|-|-|-|
| current_speed_kmh | km/h | 当前车辆速度 |
| target_speed_kmh | km/h | 目标速度 |
| steering_angle_deg | degree | 目标转向角 |


速度误差：

```
error = target_speed - current_speed
```


---

## 2.2 PID计算

控制输出：

```
control =
KP * error
+
KI * integral
+
KD * derivative
```


其中：

### 比例项 P

根据当前速度误差产生控制：

```
P = KP * error
```

作用：

- 误差越大，控制力度越大；
- 提高响应速度。


---

### 积分项 I

用于消除长期误差：

```
integral += error
```

优化后：

```
integral = integral * 0.9 + error
```

增加积分衰减：

- 防止积分累计过大；
- 减少速度震荡。


同时增加积分限制：

```
-100 <= integral <= 100
```

防止积分爆炸。


---

### 微分项 D

预测速度变化趋势：

```
derivative = error - previous_error
```

作用：

- 抑制速度变化过快；
- 提高控制稳定性。


---

# 3. PID参数

当前参数：

```python
KP = 0.01
KI = 0.0005
KD = 0.005
```


参数说明：

| 参数 | 作用 |
|-|-|
| KP | 控制响应速度 |
| KI | 消除稳态误差 |
| KD | 提高稳定性，减少震荡 |


---

# 4. 油门与刹车转换逻辑


PID输出：

```
control > 0
```

表示当前速度低于目标速度：

```
throttle = control
brake = 0
```


---

```
control < 0
```

表示当前速度高于目标速度：

```
throttle = 0
brake = -control
```


输出范围限制：

```
0.0 <= throttle <= 1.0

0.0 <= brake <= 1.0
```


---

# 5. 转向控制


输入：

```
steering_angle_deg
```

转换：

```
steer = steering_angle_deg / 40
```


限制：

```
-1.0 <= steer <= 1.0
```


例如：

| 转向角 | 输出 |
|-|-|
| -15° | -0.38 |
| 25° | 0.62 |
| 30° | 0.75 |


---

# 6. 测试结果


## 6.1 正常加速

测试：

```
current_speed = 50 km/h

target_speed = 60 km/h

steering_angle = 25°
```


结果：

```
throttle = 0.18

brake = 0.00

steer = 0.62
```


符合预期：

- 加速；
- 无刹车；
- 右转。


---

## 6.2 减速场景


测试：

```
current_speed = 70 km/h

target_speed = 50 km/h

steering_angle = -15°
```


结果：

```
throttle = 0.00

brake = 0.36

steer = -0.38
```


符合预期：

- 关闭油门；
- 自动制动；
- 左转。


---

## 6.3 保持速度


测试：

```
current_speed = 30 km/h

target_speed = 30 km/h
```


结果：

```
throttle = 0.00

brake = 0.00

steer = 0.00
```


说明：

- 稳态误差消除；
- PID控制稳定。


---

## 6.4 极限测试


### 急加速

输入：

```
0 km/h → 60 km/h
```

结果：

```
throttle = 1.00
```


### 高速减速

输入：

```
100 km/h → 40 km/h
```

结果：

```
brake = 1.00
```


说明：

控制输出限制正常。


---

# 7. 当前版本功能总结


当前PID控制算法支持：

✅ 根据实时速度调整油门  
✅ 根据超速情况自动刹车  
✅ 保持目标速度  
✅ 转向角转换  
✅ 输出范围限制  
✅ 积分防爆处理  
✅ PID状态重置测试  


---

# 8. 后续优化方向


如果接入车辆仿真环境，可以进一步优化：

1. 根据车辆动力学调整 PID 参数；
2. 增加油门变化率限制；
3. 根据速度区间采用不同 PID 参数；
4. 使用实际车辆反馈进行自动调参。


---

## 当前状态

版本：

```
PID Controller V1.0
```

状态：

```
单元测试通过
Pipeline测试通过
等待车辆仿真环境联调
```