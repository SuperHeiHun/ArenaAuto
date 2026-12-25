# ArenaAuto

版本更新内容见 [更新日志](CHANGELOG.md)。

> **项目全部由mimov2.6flash编写 bug较多介意误用**  

基于 **ADB + OpenCV + OCR** 的《胜利者的竞技场》桌面自动化工具。

支持：自动选择战力阈值内的对手 → 备战「去获胜」→ 等待结算 → 退出 → 检查挑战次数（次数为 0 时先选对手点击，由购买弹窗点「购买」）→ 循环。内置状态机、安全恢复、YAML 配置、PySide6 GUI、调试截图与 PyInstaller 打包。

内置**自动标定系统**：一键截图分析生成 1~5 对手 ROI、点击点、挑战次数与按钮配置，支持半自动拖动修正与手动 YAML 兜底（详见第 8 节）。

---

## 1. 项目介绍

- 通过 ADB 控制 Android 设备/模拟器
- OCR 识别 1~5 号对手战斗力（支持多引擎：PaddleOCR / Tesseract / EasyOCR）
- 按 **1→5 顺序**选择第一个 `power <= threshold` 的对手（不排序、不随机）
- Template Matching + OCR Fallback 识别「去获胜 / 退出 / 购买 / 确认 / 胜利 / 失败」
- 明确状态机 + 超时 + 异常恢复，识别失败**绝不**瞎点
- 调试截图、ROI 可视化、模板制作工具、YAML 配置、运行统计

## 2. 环境要求

- Windows 10/11
- Python 3.9+（建议 3.10/3.11）
- Android platform-tools（adb）
- 已开启 USB/Wi-Fi 调试的手机或模拟器

## 3. 安装 Python

从 https://www.python.org/downloads/ 安装 3.9+，勾选 **Add python.exe to PATH**。

## 4. 安装 ADB

1. 下载 [platform-tools](https://developer.android.com/tools/releases/platform-tools)
2. 解压后把目录加入 PATH，或在 `config/config.yaml` 写绝对路径：

```yaml
adb:
  executable: "D:/Android/platform-tools/adb.exe"
```

验证：

```bash
adb version
adb devices
```

## 5. 开启 Android 调试

1. 开发者选项 → 打开 **USB 调试**
2. USB 连接，或无线：`adb pair <ip>:<配对端口>` → `adb connect <ip>:5555`
3. `adb devices` 显示 `device` 状态即可

**无线 ADB（程序内）**：半自动配置步骤 1 支持直接填 `IP:端口` / 配对码 / 配对端口：

主界面 **ADB设备 → 无线连接** 也可直接连接，无需进入半自动配置向导：

1. 手机与电脑连接同一局域网，手机打开「开发者选项 → 无线调试」。
2. **已配对**：填写无线调试主页显示的「连接地址 IP:端口」，点击「连接设备」。
3. **首次配对（Android 11+）**：打开「使用配对码配对设备」，填写该窗口的「配对地址 IP:端口」和 6 位配对码。可点击「仅配对」，成功后填写主页的连接地址再连接；也可一次填齐后点击「连接设备」，程序会先配对再连接。
4. 配对端口和连接端口通常不同，请以手机显示为准，不要混用。传统 ADB TCP 模式只填写 `IP:5555`（需提前启用 TCP 模式）。
5. 连接验证成功后自动选中该设备，并写入当前配置文件的 `adb.serial`。操作在后台线程执行；配对码不保存到配置。自动化运行或设备操作期间需先停止/等待。

- **无线连接并写入配置**：配对（可选）→ `adb connect` → 成功后把完整序列号（如 `192.168.10.12:5555`）写入 `config.yaml` 的 `adb.serial`
- **仅配对**：Android 11+ 无线配对码
- **USB→tcpip 5555**：USB 设备开启 TCP 监听后再无线连接

## 6. 安装依赖

```bash
cd ArenaAuto
python -m pip install -U pip
pip install -r requirements.txt
```

> PaddleOCR 首次运行会下载模型，需网络。若 Windows/Python 组合不兼容，程序会自动回退到其他 OCR 或进入安全空 OCR 模式（战力识别失败并走恢复流程，**不会**误点）。

仅开发测试：

```bash
pip install -r requirements-dev.txt
```

### 6.1 GPU OCR（Windows AMD/Intel/NVIDIA 显卡）

AMD/Intel 显卡无法通过 EasyOCR（CUDA）加速。项目提供基于 **RapidOCR + ONNX Runtime DirectML** 的可选 OCR 后端，检测与识别模型都跑在显卡上（DirectML 官方支持 AMD GCN 1 代及以上，RX 580 满足要求）。

在项目目录执行（使用独立环境，不改动现有 Python/CUDA 设置）：

```bat
python -m venv --system-site-packages .venv-gpu
.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

然后双击 `start_gpu.bat`（或 `.venv-gpu\Scripts\python.exe scripts\run_gpu.py`）。启动脚本只选择装有 GPU 依赖的 Python 环境，OCR 引擎和设备**以保存的 Config 为准**，不会强制覆盖。首次没有配置时选择可用的 rapidocr + auto；已有配置可在主界面选择 rapidocr + directml 后点「保存配置」。

以上命令用于源码运行。GitHub Actions 构建的桌面版已包含 RapidOCR、DirectML 运行时和模型，直接运行 `ArenaAuto.exe`；首次无配置时选择 RapidOCR + auto，并默认开启「自动初始化」。有可用 DirectML 时使用 GPU，否则明确回退 CPU，无需另外安装 Python 或模型。

- **OCR 设备**：`directml`（AMD/Intel/NVIDIA 均可）、`cuda`（NVIDIA，配合 easyocr）、`cpu`、`auto`。
- **GPU 编号**：DirectML 的 DXGI 显卡编号，双显卡机器可改 0/1；不是 ADB 设备编号。
- **GPU 不可用时回退 CPU**：开启后 DirectML 初始化或推理失败会自动退回 CPU 并在日志中说明；关闭则直接报错，不会把 CPU 误标成 GPU。
- 运行时日志 `OCR Ready (rapidocr) device=DirectML GPU 0` 表示 GPU 生效；`device=CPU` 表示回退。
- 验证（只读本地图片，不连接设备）：`.venv-gpu\Scripts\python.exe scripts\check_gpu_ocr.py testimg\选择对手.jpg testimg\结算.jpg --targeting`

本机实测（1600×720，RX 580，暖机后）：整图 OCR 约 0.4–0.7 秒，对比同模型 CPU 约 2.3 秒；包含数字多帧复核的自动选人阶段约 0.6 秒（原 EasyOCR CPU 约 11 秒）。数字为参考值，不同显卡/驱动会有差异。

已验证的行为与限制：

- 检测和识别两个会话都会确认 `DmlExecutionProvider` 生效，只挂上 GPU 名称但实际走 CPU 的会话会被拒绝。
- 会话按 DirectML 要求关闭内存模式并串行执行；识别调用使用锁保护。
- 数字 ROI 自动改用“仅识别”模式跳过重复的文本检测，速度更快。
- RapidOCR 没有 EasyOCR 的数字白名单；战力仍由严格解析和数字 ROI 多帧校验把关，不会把“金币67499”当战力。
- 新模型可能把挑战次数 `4/5` 的斜杠读成 `1`。程序只在图中确认存在斜杠字形后，才分别复核两侧数字；没有斜杠证据不会把 `415` 猜成 `4/5`。
- 默认中/日文 OCR 模型随 wheel 内置（约 30 MB）；韩文和 EasyOCR 语言模型可按下节说明预装，或在首次选择时下载并校验。
- PyInstaller 打包：装好 GPU 依赖后，`ArenaAuto.spec` 会自动收集 RapidOCR/ONNX Runtime 的 DLL、配置和模型；未安装这些包的普通构建不受影响。

### 6.2 韩语 / 日语模型（RapidOCR 与 EasyOCR）

主界面「OCR 语言」可选择中文、日语、韩语，点击「保存配置」持久化到 `ocr.lang`。切换语言会重建懒加载 OCR，不会误复用另一种语言的模型。

| 引擎 | 日语 | 韩语 |
|---|---|---|
| RapidOCR | 使用内置 PP-OCRv6 多语言模型，无需重复下载 | 使用 PP-OCRv5 检测器与专用韩文识别模型，保留 DirectML/CPU 路径 |
| EasyOCR | 加载 `ja + en` / `japanese_g2.pth` | 加载 `ko + en` / `korean_g2.pth` |

EasyOCR 的中文、韩语、日语使用独立 Reader，并按语言和设备缓存；不把不兼容的三种语言塞进同一个 Reader。AMD/Intel 显卡仍使用 RapidOCR + DirectML；EasyOCR 使用 CPU 或可用的 NVIDIA CUDA，不能选择 DirectML。

预装两种引擎的语言模型（当前 Python 环境需已安装对应引擎）：

```powershell
.venv-gpu\Scripts\python.exe scripts\install_language_models.py --languages korean japan --engines rapidocr easyocr
```

韩语 RapidOCR 模型保存在 `resources/models/rapidocr/`；EasyOCR 的 CRAFT 检测器及韩/日识别权重保存在 `resources/models/easyocr/`。下载来自引擎官方版本清单，RapidOCR 使用 SHA-256、EasyOCR 使用官方权重 MD5 校验，并原子替换；失败不会覆盖旧模型。模型目录已加入 `.gitignore`，不会提交到 Git。切换模型不修改 ADB、坐标或购买设置。

韩服推荐配置：

```yaml
ocr:
  provider: rapidocr     # 或 easyocr；EasyOCR 需在所用 Python 环境安装
  device: directml      # EasyOCR 改为 cpu 或 cuda
  lang: korean          # ch / japan / korean；也兼容 ja、ko 等别名
```

离线检查：

```powershell
.venv-gpu\Scripts\python.exe scripts\check_gpu_ocr.py "testimg/韩-选择对手.jpg" --language korean --targeting
.venv-gpu\Scripts\python.exe scripts\check_gpu_ocr.py "testimg/韩-选择对手.jpg" --engine easyocr --language korean --device cpu
```

新 Actions 构建会下载并打入校验过的 RapidOCR 韩语模型，并对打包 EXE 增加韩语模型自检；默认轻量发布包仍不包含 PyTorch/EasyOCR，EasyOCR 兼容用于安装了该依赖的源码环境。日语模型可识别日文，但没有提供日服游戏截图，**不代表已配置日服页面/按钮关键词或验证其游戏流程**。

## 7. 配置 YAML

配置文件：`config/config.yaml`（首次启动若不存在会自动创建，默认开启「自动初始化」）。已有配置中明确保存的开关、设备、坐标和购买设置会保留；旧配置没有模式开关且没有有效对手坐标时，也默认启用自动初始化。

OCR 引擎选择统一保存在 Config 的 `ocr` 节点，主界面「OCR 引擎 / OCR 设备 / GPU 编号」选择后点「保存配置」，下次启动会恢复。可参考不含设备信息的 `config/config.example.yaml`；运行配置仍是 `config/config.yaml`，示例不会自动覆盖它。

```yaml
ocr:
  provider: rapidocr         # rapidocr | easyocr | paddle | tesseract
  device: auto              # auto | cpu | directml（RapidOCR）| cuda（EasyOCR）
  gpu_device_id: 0
  gpu_fallback_to_cpu: true
```

关键项：

| 键 | 说明 |
|---|---|
| `automation.power_threshold` | 战力阈值 |
| `automation.dry_run` | true = 只打日志不点击 |
| `automation.auto_targeting` | 界面「自动初始化」开关，保留旧配置键以兼容升级 |
| `automation.auto_targeting_save_config` | 界面「成功后保存配置」开关；默认开启。自动初始化确认进入备战页或购买成功后，把本次识别到的对手 ROI/点击按参考分辨率写入 `opponents`，其他设置不变 |
| `battle.poll_interval` | 战斗中检测间隔（秒） |
| `purchase.*` | 是否自动购买挑战次数；`buy_button`/`confirm_button` 为标定几何 |
| `opponents[].power_region` | 战力 ROI `[x,y,width,height]` |
| `opponents[].click` | 对手点击坐标 `[x,y]` |
| `opponents[].source` | 来源：`default/ocr/structure/manual/calibrated` |
| `opponents[].confidence` | 标定置信度 0~1 |
| `challenge_count.region` | 挑战次数 ROI（与旧 `challenge_region` 兼容） |
| `screen.reference_*` | 参考分辨率（用于缩放） |
| `templates.*` | 按钮模板路径与阈值 |
| `version` | 配置版本（当前 2，旧版自动迁移） |
| `calibration.*` | 标定参数：padding、weights、阈值（见下节） |
| `buttons.*` | 标定按钮几何：`region/click/confidence/source` |
| `result.*` | 结算页 `victory/defeat/exit` 几何 |

**当前仓库不包含真实游戏坐标**，默认 `power_region` / `click` 为占位值 `[0,0,100,50]` / `[0,0]`。开启「自动初始化」时从截图实时识别，无需填这些占位项；关闭后才需要通过半自动配置或手动编辑补齐。点击坐标为 `(0,0)` 时程序会拒绝点击（防误触）。

配置来源优先级：

```text
manual（手动修改，confidence=1.0）
  > calibrated（自动标定）
  > default（内置默认）
```

手动修改过的区域（`source: manual`）在半自动配置重新标定时不会被覆盖。自动初始化成功后的「成功后保存配置」是独立的实时识别写入，会更新本次识别到的槽位；如需保留手动坐标，请关闭该开关。

**对手点击位置调整**：半自动配置步骤 3/4 中，粉色点表示选择对手时的点击位置，绿色/黄色 ROI 是战力识别区域，两者独立。可直接拖动任意粉色点（不必先点战力框）；也可在右侧选中对应对手，点击「设置点击位置」，再点击截图内实际可选中的对手卡片/按钮位置。设置后自动退出点选模式，保存时按参考分辨率换算坐标。此操作只修改配置，不会点击手机。

## 8. 半自动配置（自动标定向导）

三种配置模式，最终生成相同的数据结构：

| 模式 | 入口 | 说明 |
|---|---|---|
| 自动标定 | 主界面 `[半自动配置]` | 截图 → 自动分析 → 用户确认 → 保存 |
| 半自动修正 | 向导内 `[调整]` | 拖动 ROI / 点击点 / 重新分析后保存（`source=manual`） |
| 手动配置 | 主界面 `[手动配置]` | 直接编辑 YAML，程序打开 `config/config.yaml` |

### 使用方法

1. 连接 Android，打开游戏**竞技场页面**
2. 点击 `[半自动配置]`（或 `[重新标定]` 直接进入并允许替换）
3. 按向导 7 步确认：

```text
步骤 1：连接设备（单设备自动选中；支持无线 IP:端口 连接并写入 adb.serial）
步骤 2：确认竞技场页面（可手动点「我已确认」）
步骤 3：分析对手列表（1~5 战力 ROI + 点击点 + 置信度）
步骤 4：确认战力区域（可拖动调整）
步骤 5：分步检测按钮（按页面依次检测，结果合并）
        ① 竞技场选对手 → 购买挑战次数
        ② 去获胜页（testimg/去获胜.jpg）→ 去获胜
        ③ 购买弹窗（点对手后自动弹出）→ 购买/确认
        ④ 胜利结算 → 胜利/退出
        ⑤ 失败结算 → 失败/退出（可选）
步骤 6：测试识别（重新截图校验，禁止点击）
步骤 7：保存配置
```

按钮列表三态：`✓ 已检出` / `○ 已检测未找到（可到其它页面重试）` / `· 未检测（需切换到对应页面）`。每页只检测该页应有的按钮（`exit` 仅在结算页），跨页结果自动合并，不会互相覆盖。

4. 置信度 ≥0.90 绿色、≥0.75 黄色、否则红色 ⚠ 并要求 `[调整]`
5. 保存时若已存在 `config.yaml`，默认 **另存为** `config/config.calibrated.yaml`（可选覆盖/取消，不静默覆盖）

### 主界面按钮

```text
[半自动配置] 打开标定向导
[重新标定]   直接进入向导，允许替换配置
[测试配置]   重新截图识别竞技场/1~5 战力/挑战次数/去获胜/退出，绝不点击
[手动配置]   用系统编辑器打开 config.yaml
```

### 自动生成的 YAML（示例）

```yaml
version: 2

screen:
  reference_width: 1920
  reference_height: 1080

opponents:
  - id: 1
    power_region: [1200, 300, 220, 70]
    click: [1050, 335]
    source: calibrated
    confidence: 0.96

challenge_count:
  region: [500, 800, 150, 50]

buttons:
  go_win:
    region: [1600, 900, 250, 100]
    click: [1725, 950]
    confidence: 0.98
    source: calibrated

purchase:
  buy_button: { region: [1000, 500, 300, 100], click: [1150, 550] }
  confirm_button: { region: [1000, 600, 300, 100], click: [1150, 650] }

result:
  victory: { region: [500, 400, 300, 150] }
  defeat: { region: [500, 400, 300, 150] }
  exit: { region: [1600, 900, 250, 100], click: [1725, 950] }
```

坐标一律先按**实际截图**检测，保存时换算到 `screen.reference_*` 参考分辨率，运行时再按设备实际分辨率缩放（支持 720p/1080p/1440p 等同比例分辨率）。

### 重新标定

- 游戏 UI 变化、换分辨率、换设备 → 点 `[重新标定]`
- 单个区域微调：向导步骤 3/4/5 点 `[调整]`，拖动后该项 `source=manual`（优先级最高）
- `[全部重新标定]` 才会覆盖手动区域

### 调试文件

标定过程写入 `debug/calibration/`：

```text
original.png / ocr_overlay.png / opponent_detection.png
power_regions.png / buttons.png / challenge_count.png / final_calibration.png
```

自动生成的模板写入 `resources/templates/generated/`（不覆盖 `resources/templates/` 原模板）；运行时模板匹配失败会回退 OCR → 结构检测 → 安全停止，**绝不**因模板失败而固定坐标点击。

## 9. 准备模板

将按钮截图裁剪为 PNG，放到：

```text
resources/templates/
├── go_win.png
├── exit.png
├── buy_challenge.png
├── confirm_buy.png
├── victory.png
└── defeat.png
```

或使用 GUI「开发/调试 → 从当前截图创建模板」。模板缺失时程序仍可启动，GUI 会提示；按钮识别会尝试 OCR 文案 fallback。

**结算艺术字**：胜负文案支持 `胜  利`、`失  败` 等字间空格，也支持同一行相邻 OCR 字框的合并识别。胜负判断使用独立结果标签，不会把标题「胜利者的竞技场」当作胜利。半自动配置在结算页检测到大字后可生成胜利模板；手动配置模式的战斗循环默认仍只使用模板，自动初始化模式有独立的限频结算 OCR 兜底。

失败页与胜利页使用同一套识别规则。在半自动配置的按钮检测步骤切换到「失败结算页」，可自动识别 `失  败` 或分开的「失」「败」并生成 `defeat` 模板；保存配置后，正常战斗循环可用该模板识别 `LOSE` 并计入失败统计。模板必须来自真实失败截图，不使用胜利截图替代。

## 10. 启动程序

任选其一（推荐直接双击 `start.bat`）：

```bat
:: Windows 双击或命令行
start.bat
```

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

```bash
python start.py
```

开发环境手动启动：

```bash
python main.py
```

或：

```bash
set PYTHONPATH=src
python -m arena_auto
```

或：

```bash
python scripts/run.py
```

启动脚本会：定位 Python（含 `.venv`）→ 创建 `logs/debug/data` 目录 → 检查依赖（缺失则自动 `pip install`）→ 设置 `PYTHONPATH` → 运行程序。

## 11. 第一次运行流程

### 自动初始化（正式功能，无需预设对手坐标）

主界面勾选 **「自动初始化」**，即可绕过保存的对手 ROI/点击坐标，通过当前截图定位完整对手卡片；点击点直接复用半自动配置的算法，根据战力 ROI 向左扩展后取中心，使用相同的 `calibration.power_region_padding`、`calibration.card_extend_left` 和参考分辨率缩放。不再点击昵称/头像，也不另用卡片右侧规则。挑战次数从配置中的文字关键词附近自动读取，无需填写挑战次数 ROI。

主界面同时勾选 **「成功后保存配置」**（`automation.auto_targeting_save_config`，默认开启）时，只有点击后确认进入备战页，或购买后确认挑战次数恢复，才把本次识别到的对手战力 ROI/点击坐标按参考分辨率写入当前 `config.yaml` 的 `opponents`；只更新这些槽位，不改按钮、模板、购买、OCR 或其它设置。写入失败只告警，不阻断本轮。该保存属于实时识别结果，成功后会更新对应槽位（包括原 `manual` 项）；如需保留手动坐标，请关闭此开关。本轮运行仍使用开始时的配置快照。

启动时的“自动初始化已开启”提示表示 GUI 初始配置；如果之后改变了复选框，本轮实际模式以开始运行时的“本轮模式”日志和确认框为准。固定 ROI 模式会明确提示自动初始化未开启，并继续严格使用已标定的 ROI，不会自动切换模式。

自动初始化的整图 OCR 与半自动配置共用 `recognition/ocr_pipeline.py`：使用当前选择的 OCR 引擎、设备和 `ocr.*` 参数，原始截图优先，空结果或异常时再预处理重试，统一输出 `OCRBox(text, confidence, bbox)`。预处理放大后的识别框会换算回原截图像素，不会把放大坐标当成 ROI 或点击坐标。日志中的「布局定位输入」会显示本次使用原始还是预处理截图。数字 ROI 的多帧稳定校验和点击前图像比对仍然保留。

建议先打开竞技场，在 **开发/调试 → 测试自动选点** 检查绿框与粉色十字，再使用测试模式（dry_run）检查点击日志。这个测试只分析截图，绝不点击或修改坐标配置。

### 全部超阈值时刷新对手

主界面「连续刷新上限」默认 **3 次**（配置 `automation.max_consecutive_refreshes`，范围 0～999）。当前完整识别的对手均通过战力复核且全部 **大于** 阈值时，程序在新截图确认竞技场、刷新图标及战力区域后点击刷新。找到战力 **小于或等于** 阈值的对手，连续计数清零；OCR 失败、卡片不完整或前序缺失不会触发刷新。

- 达到第 N 次刷新点击后**立即停止**，不再读取最后一批，这是次数上限而不是要求最后一批也无合格对手。
- 未达上限时进入 `WAIT_REFRESH`，等待战力区域变化后重新读取新列表；不会因头像动画反复点击。刷新未生效、出现购买/付费弹窗或点击结果不确定时停止，不重发或自动确认。
- 设为 **0** 保留原来等待游戏自动刷新的方式，不点击刷新。测试模式只记录一次刷新动作然后停止，不真实点击、不消耗连续刷新次数。
- 刷新只匹配图标模板 `templates.refresh_opponents`，不会把「自动刷新」倒计时文字当按钮。内置中/韩截图已验证的图标；自定义模板或 `buttons.refresh_opponents.region` 可覆盖默认定位，找不到可靠图标时停止而非盲点。外部模板优先，打包默认模板从随包资源加载。

「当前状态」中的 **连续刷新次数** 实时显示 `当前次数 / 上限`，不依赖日志过滤。刷新成功后增加，找到合格对手或开始新一轮运行时清零；结束后保留最后次数，配置上限不自动重置。上限为 0 时标明自动刷新已关闭。

### 退出保存与日志类型

正常关闭窗口（包括 Alt+F4）时会自动保存界面中修改的参数、连续刷新上限、结束音效以及日志显示筛选，不必每次先点「保存配置」。运行中退出会先请求停止并等待线程结束；线程未结束、设置无效、写入失败或同一设置被外部并发修改时，提示并取消退出。自动保存只合并界面实际修改的字段，保留最新文件中的对手区域、模板、其他设置和未知字段；未检测到设备时不会清空原设备序列号。配置写入先生成完整临时 YAML，再原子替换，失败不会留下半截配置。**任务管理器强制结束、断电等不会执行关闭保存，不能保证保留未保存的界面输入。**

日志页可独立选择「日志等级」和「日志类型」：类型为 **常规 / ADB耗时 / OCR耗时 / 流程/识别耗时**。例如选择「INFO + 常规」排除耗时明细，选择「ADB耗时」只看截图、解码、点击与截图流程的耗时；警告/错误等级含义不变。类型由日志记录的结构化字段标识，不从文本猜测，文件显示如 `[INFO] [ADB耗时] ADB截图耗时…`。切换筛选会重现缓冲历史，清空同时清除历史；文件日志始终保留所有类型，不受显示筛选影响。显示选择存于 `logging.gui_level`（DEBUG/INFO/WARNING/ERROR）与 `logging.gui_category`（all/general/adb_timing/ocr_timing/flow_timing），并在下次启动恢复。

### 结束音效

参数区可开关「运行结束时播放音效」，并通过「选择音效」指定 WAV、MP3 等本机音频文件。路径留空使用系统提示音；「试听」只预览当前输入，不保存配置、不操作设备，即使自动音效开关关闭也可主动试听。更改后点击「保存配置」。对应配置为 `completion_sound.enabled`（默认 true）和 `completion_sound.path`（默认空字符串，相对路径从程序目录解析）。自定义文件不会自动复制进程序包，需保持文件可访问。

自动停止（含刷新达到上限）、手动停止和报错结束后，只在运行线程结束时播放一次；取消开始或直接退出窗口不会播放结束音效。新运行会停止上一段音效，关闭窗口也会停止试听。运行期间音效设置锁定，结束使用开始时的设置快照。自定义音频由 Qt Multimedia 异步加载和播放；缺少文件、解码器或音频后端时记录警告并回退系统提示音，不影响停止流程，也不启动外部播放器。

适用范围与安全限制：

- 支持浅色横向对手卡片，需要「请选择对手」、战力标签及玩家名称 OCR 锚点，至少两行可靠战力标签建立间距。若首行顶部边界与面板同色而完全漏检，只在战力标签紧邻列表顶部、下方完整行能给出一致间距/顶部内缩、且首行底边可见时，按邻行几何恢复首行；不会用此方法填补中间缺行或缺失首行战力标签。主体/浅色背景校验和数字 ROI 多帧复核仍不可省略。整图数字低置信度/缺失不会直接废弃整行布局，实际战力必须通过数字 ROI 复核。
- 只处理当前完整可见的卡片，跳过底部截断卡片，不推导不存在的第 5 个槽位，**暂不自动滚动**。
- 每次先做一次整图布局定位，再按 1→N 顺序只对需要读取的对手进行至少两次**新截图数字 ROI 校验**。首个合格对手确定后不再要求后续卡片的昵称/战力一致。卡片图像变化、前序对手无法验证或数字不稳定时会有限次数重新定位，仍不可靠才停止，不回退到旧坐标。
- 点击后仍通过备战/购买页面验证；重复点击未进入备战时最多尝试 `automation.auto_targeting_max_attempts` 次（默认 2）后停止。
- 点击后先等待短暂页面切换，不会因第一张截图仍为竞技场就立即重复点击。开启调试截图时，`debug/prepare/` 保存点击后页面与未切页诊断图，日志输出落点来源、卡片范围及坐标。
- 自动模式在结算模板缺失/连续未命中时会执行限频 OCR 兜底，无需额外勾选 `debug.allow_ocr_fallback`。识别到独立胜负标签及退出按钮后，将当前截图的文案裁剪缓存为**内存模板**，后续优先快速匹配，不覆盖模板 PNG 或修改坐标配置。
- 自动模式的退出按钮也允许现场 OCR 定位，避免已识别结算却因没有退出模板/ROI 无法返回竞技场；未知胜负不会计入胜利或失败统计。
- 首次无配置时默认开启；已有配置的明确选择保持不变。原手动配置模式仍可用，购买开关与上限仍然有效。
- 开始运行时显示「开始自动初始化」确认框，说明自动识别、缺失模板时 OCR 兜底、战力阈值、购买开关和测试模式，不再要求先创建模板；取消不会启动自动化。
- CPU 整帧 OCR 仍较慢，目前只用于每次布局定位；后续确认改为小数字 ROI。离线样本中模型暖机后的对手选择阶段约 11 秒，主要时间来自一次整图 OCR，数字复核通常只需数百毫秒；首次模型初始化会额外耗时。

布局预览中的 `raw` 战力只是整图初读；运行时的 `ok` 战力已通过数字 ROI 多帧校验。日志会记录每个 ROI 的实际读数与重试原因。确认读数时强制绕过 OCR 缓存，避免用同一次识别冒充多帧稳定。工作线程日志通过 Qt 排队信号实时送到主界面，不再等自动化停止后集中显示。

自动模式会在同一张原始截图上共享页面/挑战次数/对手布局的整图 OCR。挑战次数阶段的截图在一秒内可直接复用于布局；年龄 1～5 秒时仅作布局提示，必须通过新截图对整个列表侧区域的细分块校验，变化就回退新图整图 OCR，超过 5 秒直接重新定位。校验用的新图可作为第一次数字 ROI 读取，第二次仍取另一张新图；旧图不用于战力确认。任何新截图、实际点击或配置重载都会清除同帧 OCR 缓存。模板匹配复用同帧结果和缩放模板；已可靠定位的模板优先在邻近区域重新匹配，只有置信度至少 0.98 才接受，否则继续整图搜索。

确认备战页后，同帧已识别出的「去获胜」可供按钮查找使用；仍会在点击前获取新截图，默认校验整个页面及按钮区域，可识别的稳定结构另走下述路径。缺少缓存、证据过期或页面变化就走原来的新图按钮检测，不会盲点旧坐标。日志中的「布局缓存年龄 / 布局验证耗时 / 战力复核耗时 / OCR ROI 耗时 / 备战按钮复用」可区分缓存未命中、截图慢、预处理慢和推理/原图重试等情况。

对于能动态定位出右侧角色面板和底部对手摘要的备战布局，可改用稳定结构验证以避开左侧角色动画：要求缓存中已有页面标题、至少三个面板数字标签和完整摘要文字；新截图须重新定位到同一面板/摘要，并按原 1.5/3.0 阈值验证面板直边与内部、摘要、按钮和其他稳定 UI 文字。面板只排除四个露出动态背景的圆角小方块，位置/尺寸变化仍拒绝复用。白字标题若逐像素不一致，则需双向至少 99.5% 字形覆盖、白字面积比例在 0.95～1.05 之间，且仅容许按截图高度缩放的约 1.5px 微动；数字和按钮不使用此字形容差。

稳定结构无法识别时保留原整页严格校验；证据超过 5 秒（包括新截图获取期间到期）、标题变化或稳定区域变化时回退新图按钮检测。发现角色区域中的弹窗样矩形、矩形覆盖变化或稳定面板大范围变暗时，则取消点击并停止自动化，处理遮挡后重新开始；不会在疑似遮挡下退回按钮 OCR 然后继续点。此路径使用缓存 OCR 和新图像素，不重新识别旧图、不更改配置，也不省略新截图。新增日志「备战稳定结构定位耗时 / 备战结构复用校验 / 备战点击阻止」。

布局复用拒绝时会记录区域平均差、最大 16px 块差、变化块数量和最多五处最大变化的原图坐标；校验阈值保持平均差 1.5、局部块差 3.0。备战复用会区分无前帧、过期、无同帧 OCR、无合格文字、按钮不在配置 ROI 内及画面变化。开启 `debug.enabled` 和 `debug.save_screenshots` 后，画面校验拒绝还会在 `debug/debug/` 保存 `_before / _after / _changed` 三张诊断图（标红最大变化块）；保存会有额外磁盘开销，不需要取证时可关闭截图保存。

「ADB截图耗时」拆分锁等待、命令/设备 PNG 编码/传输、PNG 修复/解码；「截图流程耗时」另列缩放/状态更新/界面回调，不包含界面异步绘制完成时间。命令阶段不能仅凭此日志进一步分离设备编码和网络传输。点击时，同一已连接设备在截图开始后 3 秒内成功解码的截图，可单次替代额外的 `adb shell echo ok`；不会替代任何视觉验证或数字读取。证据用一次即清除，配置变更、重连/断连、命令失败、滑动或按键也会清除；否则仍主动探测。点击命令失败不自动重发。「ADB点击耗时」记录连接检查（含是否复用）、点击命令和实际点击等待。

`battle.result_scene_probe` 默认 `true`：自动模式每场战斗最多允许一次「大范围画面变化后稳定」信号提前探测结算 OCR；它只减少等待，不判定页面、胜负或点击。提前探测也至少间隔 5 秒，正常 OCR 仍遵守 `battle.result_ocr_interval`。设为 `false` 可关闭这一探测，恢复原限频规则；固定 ROI 模式不启用它。

韩服战力标签也兼容已观测到的 OCR 易混字 `전투럭`（`전투력` 的识别误差）；这只增加标签别名，不放宽数字格式、长度、置信度或多帧校验。前序卡片的战力未知/边界不完整时仍禁止跳过。2026-11-20 离线 DirectML 回归使用 `debug/failed/20261120_133058_ocr_power.png` 及相邻 `debug/recovery/20261120_133059.png`（1600×720，无设备连接/点击）：两图均读出 #1=1,115,642、#2=462,892；阈值 700,000 时先复核 #1，再选择 #2，点击区域沿用半自动标定的战力 ROI 左侧规则（分别约 `(1213,329)`、`(1212,328)`）。

韩服固定 ROI 若因上下留白令 RapidOCR 把 `전투력` 漏字识成 `전력`，程序会在原 ROI 的预处理和原图重试都无法严格解析后，再试一次去掉顶部 20% 留白的原图裁剪；配置坐标不变，仍须匹配受支持的战力标签和严格数字格式。`전력` 本身不会被当作有效标签。2026-11-20 保存的固定 ROI 失败截图现已在 DirectML 下稳定读取 #1=`100,761`，并通过两次相同读数确认。

离线预览（不连接设备）：

```powershell
python scripts/preview_auto_targeting.py "testimg/选择对手.jpg"
# 可选：--config config/config.yaml --output debug/auto_targeting_preview.png
```

输出默认保存到 `debug/auto_targeting_preview.png`。示例截图属于本地测试资料，不提交到 Git，需使用你自己的竞技场截图。

结算兜底默认在模板连续失败 3 次后启动（`debug.ocr_fallback_min_failures`）；每次 OCR 完成后至少等待 `battle.result_ocr_interval` 秒才允许下次探测（默认 15 秒），避免 CPU 每帧整图识别。等待超过战斗/结算超时且仍无可靠证据时，自动模式安全停止，不重复重置计时。运行期间不能同时启动调试识别或创建模板；截图预览不会把表单参数重新写进运行配置。

1. 连接设备 → 打开程序 → 「刷新设备」选择 serial  
2. 截图确认游戏停留在**竞技场页面**  
3. 默认使用 **自动初始化**，可先运行「测试自动选点」查看落点；需要人工标定时点击 **[半自动配置]**（见第 8 节）
4. 或手动：用「测试竞技场检测 / 测试OCR / 测试战力ROI」校验识别，修改 `power_region`、`click`、`challenge_count.region`  
5. 点 **[测试配置]** 校验当前配置（不点击）  
6. 建议先勾选 **测试模式（dry_run）** 跑一轮，确认日志里的点击坐标  
7. 取消 dry_run → 「开始运行」

## 12. 调试方法

- **实时截图**：刷新截图 / 1 FPS 预览  
- **开发/调试**：OCR、竞技场、战力 ROI、挑战次数、各按钮模板测试；绿框为识别框  
- **自动标定**：`debug/calibration/` 下 7 张过程截图（见第 8 节）  
- **日志**：GUI 日志页 + `logs/arena_auto.log`（标定日志前缀 `[CALIBRATION]`）；日志页「日志等级」可选 全部 / INFO / 警告 / 错误，只过滤界面显示，切换等级会按缓冲区历史重新渲染，文件日志仍记录 DEBUG 及以上
- **调试截图**：`debug/arena|prepare|battle|result|purchase|failed|recovery/calibration/`  
- **OCR 失败**：`debug/failed/power_*.png` 等  
- 统计：`data/statistics.json`

## 13. OCR 调整

```yaml
ocr:
  provider: paddle   # paddle | tesseract | easyocr | rapidocr
  device: auto       # auto | cpu | cuda（EasyOCR）| directml（RapidOCR）
  gpu_device_id: 0   # DirectML DXGI 显卡编号
  gpu_fallback_to_cpu: true
  scale: 3           # ROI 放大倍数
  threshold: true    # 二值化
  whitelist: "0123456789,"
  timeout_ms: 1500   # 软超时预算（超时仅记日志，不中断线程）
  cache_enabled: true
  cache_difference_threshold: 3.0
  power_allowlist: "0123456789,."
  challenge_allowlist: "0123456789/"
recognition:
  stable_reads: 2    # 连续一致才确认
  retry_count: 3     # 整帧重试次数
logging:
  performance: false # true → [PERF] + logs/performance.log
```

识别失败返回 `OCR_FAILED`（`None`），**不会**当成 0。

开启 `logging.performance` 时，性能日志包含状态处理总耗时（包括等待）、独立等待、截图、OCR 和模板匹配耗时。它们是嵌套指标，不要相加当作一轮耗时；比较同一设备/截图/模型暖机条件下的结果。截图传输、游戏动画和战斗时长未被这些缓存优化消除。

### 自定义 OCR 文本

默认词表同时保留国服文案，并加入 `testimg/韩-*.jpg` 对应的韩服文案：

| 用途 | 韩服默认文本 |
|---|---|
| 竞技场标题 | `승자의 줘팸터` |
| 选择对手 | `대전 상대를 선택하여 주세요` |
| 挑战次数 | `도전 가능 횟수` |
| 战力标签 | `전투력`（自动初始化与半自动配置共用） |
| 开始 | `이기러 간다` |
| 购买 | `도전 횟수 구매,구매` |
| 退出 | `나가기` |
| 胜利 | `VICTORY` |

另预置通用确认词 `확인` 和失败标签 `DEFEAT`（未提供真实失败截图，只有匹配规则测试）。韩文词间空格差异会归一化；不会把「상대 배치 확인」（查看对手布置）当作购买确认按钮，购买标定优先选择短按钮而不是弹窗标题。

**词表与模型需同时匹配**：默认 `ocr.lang: ch` 的 RapidOCR v6 模型不识别这些截图中的大多数韩文。已支持安装专用韩语模型并选择 `ocr.lang: korean`（见 6.2 节）；EasyOCR 则使用独立的 `ko + en` Reader。已有自定义关键词仍需自行保留或恢复默认；离线截图识别验证不等于已在手机上执行完整游戏流程。

新配置和「恢复默认文本」使用上述词表。已有配置/自定义文案不自动覆盖；需要新默认值时，在「自定义 OCR 文本」中点击「恢复默认文本」再「保存并应用」。

主界面「参数 → 自定义 OCR 文本」可修改竞技场标题、选择对手、挑战次数关键词，以及去获胜、退出、胜利、失败、购买、确认文案。

- 页面关键词和按钮文案均支持用英文逗号 `,` 或中文逗号 `，` 分隔多个文本，例如 `去获胜,开始挑战`，匹配任意一个即可。页面关键词也支持**每行一个**；空项自动忽略，重复项自动去重。配置名称不拆分。
- 点击「保存并应用」写入当前配置文件的 `profile`，同时更新运行识别和自动标定；「取消」不修改 OCR 配置。
- 「恢复默认文本」只重置编辑框，仍需保存才生效。
- 留空禁用对应 OCR 文本匹配，**不禁用模板匹配**；未填写的旧配置字段继续使用默认值。
- 自动化运行或识别测试期间不允许编辑。修改不改变 ROI、点击坐标或购买限制，也不会执行点击。
- 保存后在「开发/调试」使用对应按钮测试，或运行「测试配置」校验。模板仍优先匹配；结算阶段默认关闭的 OCR fallback 不会因此自动开启。

也可手动编辑 YAML，例如：

```yaml
profile:
  arena_title_keywords: ["胜利者的竞技场", "竞技场"]
  arena_select_keywords: ["请选择对手"]
  challenge_keywords: ["可挑战次数"]
  go_win_text: "去获胜,开始挑战"
  exit_text: "退出"
  victory_text: "胜利"
  defeat_text: "失败"
  buy_text: "购买挑战次数"
  confirm_text: "确认"
  min_keyword_matches: 1
```

### 13.1 OCR 性能要点

- **共享 Reader**：进程内只创建一次 EasyOCR Reader（`OcrEngine` / `EasyOCRProvider`）。
- **懒加载**：`create_ocr_provider` 立即返回 facade，模型在自动化工作线程首次识别时加载（GUI 显示 `OCR 初始化中...`）。
- **ROI + allowlist**：战力/挑战次数优先裁剪 ROI + 数字白名单，避免整图 OCR。
- **ROI 缓存**：同一 ROI 几乎不变时直接命中缓存（约 0.1ms）。
- **模板优先**：页面/按钮先走 OpenCV 模板（同分辨率 conf≈1.0 时跳过多尺度金字塔）；失败再 OCR。
- **单帧扇出**：`PowerReader.read_all` 一张截图读全部 5 个战力 ROI；仅不稳定/失败槽位重试截图。
- **合并识别**：`detect_screen_and_outcome` 一次整图 OCR 同时得到页面 + 胜负。
- **测速**（本机实测，勿编造）：

```bash
python scripts/benchmark_ocr.py --repeat 3
```

  典型结果（本机 CPU / 1600×720，仅供对照）：缓存命中 ~0.1ms；命中模板 ~40–60ms；战力 ROI 单次约数百 ms；整图 EasyOCR CPU 数秒（无 CUDA 时 `device: auto`→cpu）。

`timeout_ms` 为**软**预算：超出只打 `OCR timeout budget exceeded` 并计入 stats，不杀线程（避免死锁）。

## 14. 坐标调整

1. 参考分辨率写进 `screen.reference_width/height`（例如 1920x1080）  
2. 实际设备分辨率不同时，ROI/点击会按比例缩放  
3. 模板匹配默认多尺度 0.8~1.2  
4. 优先用 **自动标定** 生成坐标（第 8 节）  
5. 或用调试页框选功能读取 ROI，再写入 YAML

## 15. PyInstaller 打包

```bash
pip install pyinstaller
python scripts/build.py
# 或（仅执行 PyInstaller，不检查产物）
pyinstaller --clean ArenaAuto.spec
```

产物：`dist/ArenaAuto/`（含 `ArenaAuto.exe`）。  
包内包含通用资源以及已安装的 RapidOCR/ONNX Runtime DLL 与 OCR 模型。不会打入开发者的 `config/`、ZIP 备份或 `resources/templates/generated/` 本地截图；首次启动在 exe 同级生成干净配置，模板、日志、debug、data 也放在 exe 同级目录。

推荐使用 `scripts/build.py`：每次干净构建，并检查 EXE 内嵌图标、GUI 子系统及随包窗口图标。Windows 下启动 ADB / Tesseract 子进程会禁用控制台窗口，避免弹出 CMD。如果资源管理器或任务栏仍显示旧图标，可把新包完整解压到新目录，并重新固定对应的程序。不要只复制 `ArenaAuto.exe`，它需要同目录的 `_internal`。

更新或合并本地试用包时，先关闭程序，再将已验证的完整包整理到 `dist/ArenaAuto/`。保留使用中的 `config/`、`data/`、`logs/`、`debug/` 和自定义模板；清理其他测试包前先备份这些运行数据，勿把试验目录中的个人配置当作可再生成的构建缓存。`build/` 内的 PyInstaller 中间产物可以重新构建；源码测试与还原标签无需随测试包一起删除。

### GitHub Actions 构建与发布

- `main` 推送、面向 `main` 的 PR、手动运行以及 `v*` 标签均会构建 Windows x64 版本。
- Python 3.12 + `requirements-build.txt` 安装桌面依赖、DirectML OCR、内置模型和 PyInstaller，不安装 Paddle/PyTorch/CUDA。
- 构建前跑回归测试和源码 OCR 自检；构建后实际运行 `ArenaAuto.exe --self-test --report ...`，在 CPU 上加载打包 DLL/模型并推理，CI 无需显卡或 Android 设备。
- 通过后仅上传 Windows x64 ZIP，包内 `CHANGELOG.md` 为当前版本的更新日志。发布前新增 `changelogs/v版本号.md` 并更新根目录索引；只有与程序版本一致的 `v*` 标签构建通过后才创建 GitHub Release，正文使用该版本的日志。
- 已解压程序无需外部 Python 环境。DirectML 由当前显卡/驱动决定，无法启用时明确回退 CPU。

## 16. 测试

```bash
pip install pytest
pytest tests -q
```

覆盖：战力解析、坐标缩放、配置校验、状态机、对手选择、模板匹配与页面识别、购买流程（次数为 0 → 选对手 → 弹窗购买），以及自动标定（ROI 扩展、坐标映射、1~5 对手检测、结构推导、YAML v2 迁移、按钮分页检测、验证流程不点击）与无线 ADB（IP:端口解析、pair code、写入 `adb.serial`）。

## 17. 安全设计（重要）

```text
识别失败 ≠ 默认成功
识别失败 ≠ 默认失败
识别失败 ≠ 默认点击
```

- 对手战力 OCR 失败 → 不选择、进恢复  
- 未找到按钮 → 不点击固定坐标  
- 未知页面 → 尝试 BACK（可配置），超过 `recovery.max_attempts` → ERROR 停止  
- 每个状态有 timeout  
- 停止按钮使用 `threading.Event`，长等待可中断  
- 购买有 `max_per_session` 上限，购买后必须 OCR 确认次数恢复  
- 挑战次数为 0 时：**先读战力并点击对手** → 游戏弹出购买弹窗 → 点「购买」→（如有）点「确认」→ OCR 校验次数恢复；未弹窗则超时进恢复，不会在竞技场页盲找购买按钮  
- 自动标定 / 测试配置全程**只读**（截图+识别），绝不点击  
- 标定失败不会写入错误坐标；低置信度必须提示用户调整  

## 18. 常见问题

### ADB 连接失败

1. `adb kill-server` → `adb start-server`  
2. 确认 `adb devices` 为 `device` 而非 `unauthorized/offline`  
3. 配置里写 adb 绝对路径  
4. 模拟器多开时选对 serial  
5. 程序内置 `reconnect_attempts` 自动重连  

### 无线 ADB 连不上

1. 手机与电脑同一局域网，系统无线调试已打开  
2. Android 11+ 先用系统里的**配对码 + 配对端口**点「仅配对」，再用 **IP:连接端口**（常见 5555）点「无线连接并写入配置」  
3. 连接成功后 `adb.serial` 应为 `ip:port`；失败看 GUI/日志错误（配对码格式、端口不对、未开启无线调试）  
4. USB 可先点「USB→tcpip 5555」再拔线重连  

### OCR 识别失败

1. 看 `debug/failed/power_*.png` 是否裁剪正确  
2. 调整 `power_region` 与 `ocr.scale`  
3. 切换 `ocr.provider`（AMD 显卡可试 rapidocr + directml，见 6.1 节）
4. 确认文字清晰、无动画遮挡  
5. 保持 `stable_reads>=2` 防抖  

### 模板匹配失败

1. 模板应从**同一设备同一分辨率**截取  
2. 降低 `threshold`（如 0.75）  
3. 重新制作更干净的按钮 PNG  
4. 依赖 OCR fallback（文案在 `profile.*_text`）  

### 自动标定不准

1. 看 `debug/calibration/*.png` 定位是 OCR 还是结构问题  
2. 向导内对低置信度项 `[调整]` 拖动修正（记为 `manual`）  
3. 确认停留在竞技场页面、无动画遮挡后 `[重新分析]`  
4. 换分辨率/换 UI 后点 `[重新标定]`  
5. 调整 `calibration.*`（padding、weights、阈值）后重跑  

### 程序停在 RECOVERY

1. 看 `debug/recovery/` 当时画面  
2. 识别到竞技场/备战/结算等已知页面本身不算有效进展；连续恢复计数只在确认一轮结算已返回竞技场，或购买后确认挑战次数恢复时清零。超过 `recovery.max_attempts` 会安全停止，避免同一 OCR 失败无限循环
3. 检查游戏语言与 `profile` 关键词、OCR 引擎/语言是否匹配；修复配置后再启动
4. 必要时手动回到竞技场再启动；超时问题再检查 `timeouts.*`

### 打包后找不到配置/模板

- 用户数据一律在 **exe 同级** `config/`、`resources/templates/`、`logs/`、`debug/`、`data/`  
- 不要只拷贝 exe，保留同级生成的目录  

## 19. 目录结构

```text
ArenaAuto/
├── main.py
├── ArenaAuto.spec
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── LICENSE
├── config/config.yaml            # 手动/运行配置
├── config/config.calibrated.yaml # 自动标定默认另存路径
├── resources/templates/          # 手工模板
├── resources/templates/generated/ # 自动标定生成的模板
├── debug/calibration/            # 标定过程截图
├── scripts/run.py
├── scripts/build.py
├── src/arena_auto/
│   ├── app.py
│   ├── paths.py
│   ├── adb/controller.py
│   ├── adb/wireless.py           # 无线 IP:端口 / pair / tcpip
│   ├── automation/{controller,state_machine,selection,states}.py
│   ├── recognition/{ocr,template,screen,detector}.py
│   ├── config/manager.py         # 含 ConfigMigrator v1→v2
│   ├── calibration/              # 自动标定
│   │   ├── wizard.py             # 7 步向导 + CalibrationCanvas + 无线连接
│   │   ├── analyzer.py           # 分析编排 + 分页按钮检测 + 验证
│   │   ├── screen_analyzer.py    # 页面/OCR 分析
│   │   ├── opponent_detector.py  # 1~5 对手多特征评分检测
│   │   ├── button_detector.py    # 分页按钮 OCR（arena/prepare/…）
│   │   ├── roi_detector.py       # 战力 ROI / 挑战次数
│   │   ├── template_generator.py # generated/ 模板生成
│   │   ├── coordinate_mapper.py  # 实际像素 ↔ 参考分辨率
│   │   └── models.py             # Calibration* 数据模型
│   ├── logging/logger.py
│   ├── debug/recorder.py
│   ├── models/{config,recognition,state}.py
│   └── gui/{main_window,widgets,workers}.py
├── tests/                        # test_calibration / test_wireless_adb 等
└── build/
```

## 20. 后续扩展

架构预留：`ArenaProfile`（多游戏关键词）、多设备、多竞技场配置、更多 OCR Provider、定时运行、统计导出等。请勿把单一游戏文案硬编码进底层模块。

## 21. 免责声明

本工具仅供学习与个人效率研究。使用自动化脚本可能违反游戏服务条款，请自行承担风险。
