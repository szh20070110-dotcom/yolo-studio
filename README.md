# YOLO 实时识别（YOLO Studio）

一个面向 Windows 的 YOLO 桌面工具箱：**实时识别 + 多目标追踪 + 手动框选 + 数据标注 + 模型训练 + 可移植训练包导出**，全部集中在一个 Tkinter 图形界面里。

> **联系方式 / Contact**
>
> 作者：szh20070110-dotcom
> 邮箱：**szh20070110@gaiml.com**
> 如有需要（使用问题、二次开发、定制需求、合作等），欢迎联系。

![YOLO 数据标注界面](docs/screenshots/annotation.png)

---

## 功能特性

- **多种识别源**
  - 屏幕识别（dxcam / mss 后台截图，自动遮挡本窗口区域）
  - 摄像头识别（Windows 优先 MSMF 后端，自动回退 DSHOW）
  - 打开图片 / 视频（支持常见图片格式与视频循环播放）
  - 界面右下角实时显示 FPS、目标数、类别统计、推理耗时和来源
  - 窗口可自由缩放（最小 720×520），按钮自动换行、状态栏自动收缩
- **多目标追踪与轨迹**
  - 基于 ByteTrack 为每个目标分配 `#ID`，并绘制彩色运动轨迹
  - 工具栏「追踪」复选框或 `T` 键随时开关，状态自动保存
  - 目标消失约 1.5 秒后轨迹自动清除，切换模型/识别源自动重置
- **类别筛选与报警**
  - 点击「类别」按需勾选只显示某些类别（每个模型单独记住）
  - 检测记录：识别帧数、累计目标数、各类别计数
  - 可选自动保存带框截图（`records/images/`）与报警提示音
  - 检测日志自动写入 `records/detections_日期.csv`
- **手动框选**
  - 画面中直接拖动鼠标拉框，输入或选择类别（支持中文/新类别）
  - 可保存为训练样本到 `manual_dataset/`（YOLO 格式，同图多框自动合并）
- **数据标注（自动标注 + 手动修正）**
  - 自动标注当前 / 自动标注全部（批量推理，最多 8 张一批，带进度条、可停止）
  - 支持「跳过已有框的图片（保留手动修改）」
  - 手动标注：拖框新建、点选、拖动移动、8 个控制点缩放、右键删框、`Delete` 删除、`Ctrl+Z` 撤销、`Ctrl+S` 保存
  - 保存为 YOLO 数据集（自动约 8:2 划分或指定 train/val），自动生成 `images/`、`labels/`、`data.yaml`、`classes.txt`
- **模型训练**
  - 校验 YOLO 数据集完整性，自动生成数据集模板与 `data.yaml`
  - 选择基础模型（yolo11n/s/m/l、yolo26n 或自训练模型）、训练轮数、图像尺寸、批大小、运行名
  - 后台训练实时输出日志与进度条，可随时停止并保留 `last.pt`
  - 训练完成后一键应用到实时识别
- **可移植训练包导出**
  - 训练完成后自动导出（可取消勾选）文件夹 + 同名 zip
  - 包含 `images/`、`labels/`、`weights/best.pt`、`last.pt`、仅含相对路径的 `data.yaml`、`train.py`、`train.bat`、`args.yaml`、`results.csv`、`export_info.yaml`、`README.txt`
  - 复制到其他电脑安装 `ultralytics` 后直接 `python train.py` 即可重新训练
- **设置持久化**
  - 模型、置信度、窗口置顶、报警、自动截图/日志、追踪开关、类别筛选、自定义模型路径等自动保存到 `yolo_settings.json`

| 实时检测 + 追踪 | 训练 + 自动导出 |
| --- | --- |
| ![实时检测与多目标追踪](docs/screenshots/tracking.png) | ![训练与导出](docs/screenshots/training_export.png) |

| 手动框选 | 数据标注 |
| --- | --- |
| ![手动框选](docs/screenshots/manual_box.png) | ![数据标注](docs/screenshots/annotation.png) |

| 类别筛选 | 检测记录与报警 |
| --- | --- |
| ![类别筛选](docs/screenshots/class_filter.png) | ![检测记录与报警](docs/screenshots/records_alarm.png) |

| 响应式布局 | 最小窗口 |
| --- | --- |
| ![响应式布局](docs/screenshots/responsive_layout.png) | ![最小窗口](docs/screenshots/responsive_min.png) |

## 环境要求

- 操作系统：Windows 10 / 11（主要开发和测试环境）
- Python：3.10+（在 Python 3.12 上测试）
- GPU：NVIDIA 显卡可选（有 CUDA 时自动使用 GPU，否则使用 CPU）
- 测试环境：Ultralytics 8.4.255、torch 2.11.0 (CUDA 13.0)、OpenCV 5.1、RTX 5070 Laptop

## 快速开始

```bash
# 1. 安装依赖（建议在虚拟环境中）
pip install -r requirements.txt

# 2. 启动软件
python yolo_studio.py
```

首次使用某个模型（如 `yolo11n.pt`）时 Ultralytics 会自动下载权重；也可以把 `.pt` 文件手动放到本目录后选择。

## 打包为 exe

```bash
pip install pyinstaller
python -m PyInstaller --noconfirm --clean yolo_studio.spec
```

- 输出目录：`dist\YOLO实时识别\`，入口为 `dist\YOLO实时识别\YOLO实时识别.exe`（PyInstaller onedir 模式，需连同 `_internal` 一起分发）
- 修改图标或资源后请加 `--clean`（或删除 `build/` 目录），否则 PyInstaller 可能复用旧的 exe 缓存
- `yolo_studio.spec` 已包含 ultralytics / lap 的元数据、mss、dxcam 隐藏导入和图标文件

## 使用说明

完整功能说明见 [使用说明.md](使用说明.md)。

快捷键：`1` 屏幕识别 · `2` 摄像头识别 · `B` 手动框选 · `T` 追踪 · `S` 截图 · `Q` 退出 · `Esc` 退出框选/关闭窗口

## 目录结构

```
yolo_studio.py        主程序（单文件，Tkinter GUI + YOLO 推理/标注/训练）
yolo_studio.spec      PyInstaller 打包配置
yolo_icon.ico / png   应用图标（源图 yolo_icon_source.jpg）
使用说明.md           详细使用手册
requirements.txt      Python 依赖
docs/screenshots/     界面截图
LICENSE               GNU AGPL-3.0
```

运行后会在程序目录生成：

- `records/` 检测日志 CSV 与自动截图 `images/`
- `manual_dataset/` 手动框选保存的训练样本
- `annotated_dataset/` 数据标注默认输出目录
- `exports/` 导出的可移植训练包（文件夹 + zip）
- `runs/train_custom/` 训练输出
- `snapshots/` 手动截图
- `yolo_settings.json` 设置文件

> 注意：打包后的 exe 所在目录必须具备正常的读写权限；不要把 exe 放在被沙箱/低完整性策略限制的目录中，否则摄像头、文件写入等功能可能被系统拦截。

## 常见问题

- **摄像头打开失败？** 确认摄像头未被其他程序占用；代码会优先尝试 MSMF，失败后回退 DSHOW。
- **屏幕识别帧率低？** 优先使用 `dxcam`（DXGI Desktop Duplication），不可用时自动回退 `mss`；屏幕静止时抓帧线程会降低空转。
- **打包后 Ultralytics 尝试自动 pip 安装？** 程序已设置 `YOLO_AUTOINSTALL=false` 并打包了 `ultralytics`/`lap` 元数据，避免冻结环境里递归启动自身进程。
- **模型权重或数据集太大不想提交？** `.gitignore` 已忽略 `*.pt`、`runs/`、`exports/`、数据集目录等，请自行按需调整。

## 许可证

本项目依赖 [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0），因此本项目同样以 **GNU AGPL-3.0** 发布，见 [LICENSE](LICENSE)。如果需要在闭源商业产品中使用，请自行联系 Ultralytics 获取商业授权，或遵守 AGPL-3.0 的开源义务。

## 联系作者

- GitHub：[@szh20070110-dotcom](https://github.com/szh20070110-dotcom)
- Email：**szh20070110@gaiml.com**

如本项目对你有帮助，欢迎 Star、提 Issue 或邮件联系。
