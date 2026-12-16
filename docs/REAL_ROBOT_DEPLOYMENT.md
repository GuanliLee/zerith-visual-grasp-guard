# 真机部署与验收

**项目名**　`zerith-visual-grasp-guard`
**英文标题**　Zerith Visual Grasp Guard
**GitHub 描述**　Vision-gated grasping for Zerith robots using YOLO, front-slot verification, and VLA action gating.

当前已实测机器人头相机到 104 类 YOLO 的链路，并用两款 Izze 的 42 张真机图离线复核了停手逻辑。真机执行客户端的动作发送和队列撤销接口还需接入并验收。仿真闭环的 144 回合结果见[实验复盘](../README.md)。

## 1. 部署位置

| 组件 | 在哪里运行 | 作用 |
| --- | --- | --- |
| 头相机和 YOLO | 机器人本机，实验服务端口 `7882` | 接收头相机原图，返回 SKU、框、分数 |
| π0.5 VLA | VLA 推理主机，实验服务端口 `18884` | 加载原左手 10,000 步模型，输入三路相机图、当前 23 维状态和原任务指令，返回 `50×23` 动作块 |
| 视觉停手和动作队列 | 当前实际运行真机抓取控制客户端的主机 | 从视觉线程取最新前排判定，在动作发送前决定放行、等待或清队列 |

相机服务、VLA 服务和执行客户端须在现场分别核对。历史服务地址和端口供对照，在线状态要用当次健康检查确认。

## 2. 启动顺序

### 先核对相机和 YOLO

在机器人本机运行只读健康检查。返回应有 `ok=true`，模型应为 `yolo26m_head_104sku_20261122_recall91_candidate.pt`，SHA-256 前缀为 `1b2491f1`。

```bash
curl --fail --silent --show-error http://127.0.0.1:7882/health
```

用现场相机客户端采一轮静态摆货。YOLO 的 `/predict` 接收头部原图，示范请求体为 `{"images": ["<JPEG base64>"]}`。记录框、SKU、置信度、真实帧号和采图时间。分别摆放葡萄柚和黑莓，采图期间机械臂保持静止。

左手目标槽位先做前排标定。历史回放用固定 640×480 头相机的二维 ROI。改变相机姿态、货架摆位或槽位时重新标定，并用「前排空、后排有正确款」检查 ROI 能否把后排排除。Isaac 仿真的 RGB-D 核验要在真机具备配准深度和对应标定后单独验收。

### 再确认 VLA 权重和动作协议

在现有 VLA 客户端使用的 Python 环境里查询 WebSocket 元数据。设置本地 `VLA_WS_URL` 为现场 VLA 地址。下面命令只查询模型信息，适用于已启动的原服务。

```bash
python - <<'PY'
import asyncio
import json
import os

from websockets.legacy.client import connect


async def main():
    async with connect(os.environ["VLA_WS_URL"], open_timeout=5) as ws:
        await ws.send(json.dumps({"type": "metadata"}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        m = reply["metadata"]
        assert (m["kind"], m["step"], m["state_dim"], m["action_horizon"]) == ("left", 10000, 23, 50)
        for name in ("model_name", "checkpoint", "action_encoding"):
            print(name, m.get(name))


asyncio.run(main())
PY
```

如服务未启动，在实际分配的 GPU 环境用现有左手服务入口加载 `left_b64_s10000_20261110/step_010000/model.safetensors`。判断是否加载正确以元数据为准。原服务返回带关节名的动作，现有客户端完成解码后再交给 `infer_chunk`。先用一次真机观测做**只推理不下发**，核对头部、左腕、右腕的图像顺序，23 维关节顺序、单位、开合方向，以及输出的形状和首条动作与当前状态的差值。

### 最后接入单步发送

入口在[队列接线示例](../examples/connect_example.py)的 `send_one(plugin.step(observation))`。现场接入时把这行放在「取出一个候选动作」和「下发到原控制器」之间。

| 适配接口 | 现场绑定 |
| --- | --- |
| `infer_chunk` | 用最新图像和实测状态调用 VLA。主循环读取后台推理结果。 |
| `recognize` | 读视觉线程输出的最新前排证据，使用真实采图时间和帧号。过期、断流或无法确认时进入等待。 |
| `cancel_robot_queue` | 同时清除待下发动作和下位机缓存，按原控制器接口确认撤销生效。迟到的旧 VLA 结果也要丢弃。 |
| `idle_command` / `send_one` | 由原控制器处理保持和单步发送，核对关节限位、单位、夹爪值和异常时的控制器行为。 |

入口示例采用 30 Hz 和原实验的 23 维动作协议。部署前核对真机控制频率和反馈映射，视觉请求放在独立线程。若其他节点也能给同一机械臂下发任务动作，先核对发送入口并收敛到同一执行链路。软件识别门控处理商品选择，由真机原有的急停、隔离和运动安全功能负责现场防护。[机器人调试和运行安全参考](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)

## 3. 按阶验收

1. **纯离线**　在项目根目录运行 `python -m examples.connect_example` 和 `python -m examples.replay_camera_evidence`。核对开爪保持、旧响应丢弃、补回后重新请求。
2. **真机影子模式**　真实相机、状态和 VLA 都接上，底层指令只记录。测正确款、空位、错款、前空后有、前错后有、补回和转罐。额外模拟相机断流、旧推理迟到、底层队列撤销失败，逐项核对恢复条件与原控制器的故障处理。
3. **现场低速闭环**　由现场人员按机器人的调试规程启用执行。先跑一直有货，再跑起点空位和起点错款。最后验证中途拿走或换错，使用可在工作区外操作的换货方式，人员留在机器人工作区外。换货动作和自动恢复都受现场控制器和操作流程约束。[机器人调试和防护参考](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4)

| 动作验收项 | 记录什么 |
| --- | --- |
| 起点缺货或错款 | 误伸手次数、合爪命令数、实际碰货数。前空后有、前错后有应同样保持等待。 |
| 中途拿走或换错 | 干预时刻、停止下发时刻、实际停稳时刻。开爪保持 30 秒从实际停稳计。 |
| 恢复与抓稳 | 用新帧和停稳后的状态发起新推理。分别记录恢复推理、带离货架、结束仍持物。 |

**现有代码的待验证点**　已进入接近状态时，插件把一次视觉未确认当成可容忍的漏检。真机图回放里，明确换错款的第一帧也能放行伸手，合爪已被拦下。如果验收要求看到明确错款后的第一帧就停伸手，须让视觉回调区分「明确错款」和「暂时看不清」，并在动作发送前对前者立即清队列。该行为需先通过影子模式再进入实机执行。
