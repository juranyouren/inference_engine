# SIG27 公司 API · Windows Tree 评测

这个包只跑已验收的 SIG27 Tree 评测，不包含 Competition、Cooperation 的 API 后端。不安装 Ascend、Torch 或 vLLM。需要公司 Windows 上已有 Python 3（建议 3.11 或 3.12）、公司内网/VPN、现有 OpenCode 配置，以及获准保存的 DatasetNew。

## 放入数据并运行

把运行包解压到公司批准的本地目录。下列两种输入任选其一：

- 把已生成的 `SIG27_DatasetNew.zip` 放在解压目录中。ZIP 内路径形如 `DatasetNew/<类别>/<标签.json>`。此前 51 条的冒烟 ZIP 也可用于冒烟。
- 或直接把解包后的 `DatasetNew` 放在解压目录中，四个类别为其直接子目录；数据可能仍叫 `Dataset新`，可用 `-DatasetRoot` 指向它。

在解压目录打开 PowerShell，先跑一条：

```powershell
.\Run-SIG27-CompanyAPI.ps1 -Smoke -AllowPrivateHttp -DatasetZip .\SIG27_DatasetNew.zip
```

看到 `EVALUATED: 1/1; FAILED: 0` 后，再跑全量：

```powershell
.\Run-SIG27-CompanyAPI.ps1 -AllowPrivateHttp -DatasetZip .\SIG27_DatasetNew.zip
```

如果数据已经位于本目录的 `DatasetNew`，省略 `-DatasetZip`。如果没有获准使用公司明文内网 HTTP，不传 `-AllowPrivateHttp`，请使用公司 HTTPS 入口。启动器本地创建 .venv；依赖缺失时通过机器配置的 pip 源安装 CPU 依赖。不会改变系统 Python，也不会读取包外的源码。若公司 PowerShell 策略不允许脚本，可按公司规则用已有 Python 环境运行 `run_company_windows.py`，可以先查看 `--help`。

## 固定口径与输出

全量仍是 4 类、每类 200 份标签。每类前三轮训练 50/100/150，分别测紧随的 50 条；仅切换 Selector 模型后端，Tree 本地 CPU 训练、重排和指标使用原评测入口。每轮使用同一训练 prompt 发两次独立 SSE 请求（共 24 次），保留原两份选择样本的合并流程。不使用其他模型的 tokenizer 强行截断，也不把 API 失败替换成默认特征。新模型结果不能直接当成此前 454/600 的复现。

读取本机 `$HOME/.config/opencode/opencode.jsonc` 的 `myllm`、`maas-glm-5.1-zhipu`，支持 Authorization、apiKey、环境变量引用。不记录地址和 Key、不走代理、不跟随重定向。请求使用 SSE、JSON 响应与关思考。模型只收到训练集派生的字段目录、SOP 和候选根因，不发整份标签文件或测试集真值。输出含派生的评测结果与选择记录，仍应留在公司批准的目录。

运行时打印 `RESULT_DIR:`，其下 `tree/metrics.csv` 和 `tree/evaluation.json` 是汇总。全量结束应显示 `EVALUATED: 600/600; FAILED: 0`。运行包未包含公司数据、内网地址、Key、权重、旧跑次或个人配置。

发布验证：使用模拟 SSE 和合成标签，冒烟 1 条、全量 600 条均跑过真实 Tree 入口；未在公司 Windows 上代跑真实评测。

