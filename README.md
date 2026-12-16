# Zerith Visual Grasp Guard

给 Zerith 左手抓取增加视觉放行和停手逻辑。YOLO 识别商品和位置，前排检查确认检测框对应可抓的槽位，π0.5 VLA 提供抓取动作。停手逻辑在动作下发前运行，目标缺失或前排错款时阻止合爪。正确款补回并重新确认后，系统用当前观测请求新动作。

## 已验证结果

| 验收项 | 结果 | 评估范围 |
| --- | --- | --- |
| 仿真闭环防误抓 | **144 个回合中记录到 0 次误抓** | 24 个 SKU、两个槽位、三种场景 |
| 缺货或换错款时停手 | **76/76** 次开爪等待满 30 秒 | 实际触发中途拿走或换错款的回合 |
| 正确款补回后恢复推理 | **74/76** 次使用新观测恢复推理 | 同一批实际触发中途干预的仿真回合 |
| 两款 Izze 真机头图离线回放 | **42/42** 条动作判定与历史记录一致 | 真实相机图提取的视觉证据，用于验证软件动作判定 |

仿真闭环和真机离线回放分别计分。测试条件、验收口径与完整对照见[实验报告](docs/EXPERIMENT.md)。

## 快速复现

需要 Python 3.9+ 和 NumPy。在仓库根目录执行以下命令。示例用模拟控制反馈，回放用已归档的判定输入。

```bash
python -m pip install -r requirements.txt
python -m examples.connect_example
python -m examples.replay_camera_evidence
```

第一条示例复核开爪等待、撤销待执行动作、丢弃迟到的 VLA 响应和用新观测重新请求。第二条逐帧重放 42 条真实头相机采集后提取的视觉证据，复核起点等待、继续伸手和合爪三种结果。

## 运行链路

```mermaid
flowchart TD
    A["任务 SKU 和前排槽位"] --> B["YOLO 检测和前排确认"]
    B --> C{"观测新鲜且确认目标？"}
    C -->|满足确认条件| D["VLA 请求或现有动作队列"]
    D --> E["动作下发前逐步检查"]
    C -->|缺货、错款或证据不足| F["按状态拦合爪或清队列开爪等待"]
    E -->|再次失去确认| F
    F --> G["连续 3 次确认正确前排"]
    G --> D
```

- [izze_stop/](izze_stop/) 保存预抓取状态机及 RGB-D 前排筛选的独立实现。
- [examples/](examples/) 有动作队列接入示例和离线回放。
- [experiments/b_group/](experiments/b_group/) 保存 B 组训练和窗口提取的参考源码及依赖说明。
- [results/](results/) 保存聚合报告、逐回合数据和回放输入。
- [真机部署说明](docs/REAL_ROBOT_DEPLOYMENT.md)列出了相机、VLA 和执行客户端的接入顺序，以及影子模式和实机验收条件。

## 仿真录像

| 录像 | 观察重点 |
| --- | --- |
| [Bubbly Raspberry 第一槽位](videos/bubbly-slot0-comparison.mp4) | 一直有货，中途拿走再放回，中途换成错款再换回 |
| [Monster White 第二槽位](videos/monster-white-slot1-comparison.mp4) | 换槽与转罐 45° 后的三场景对比 |
| [Izze Grapefruit](videos/simulation-izze-grapefruit-mid-reach-stop-and-recovery.mp4) | 伸手中拿走与换错款的双视角停手及恢复 |
| [Izze Blackberry](videos/simulation-izze-blackberry-mid-reach-stop-and-recovery.mp4) | 黑莓作为目标，伸手中拿走与换错款后恢复 |
| [Izze Grapefruit 带时间标注](videos/simulation-izze-grapefruit-mid-reach-stop-and-recovery-annotated.mp4) | 查看拿走、换错、开爪等待与换回正确款的时间点 |
| [Izze Grapefruit 四场景](videos/simulation-izze-grapefruit-four-scenario-closed-loop.mp4) | 起点空位、起点错款、空位补货、错款换回的头部与腕部对照 |

这些录像来自仿真。Izze 录像为专项验证，Bubbly 和 Monster White 来自后续 24 款闭环。评估计分以结果文件为准。
