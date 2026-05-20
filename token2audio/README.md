# Token2Audio 本地实现

## 概述

这个模块提供了GLM-4-Voice audio token到音频文件转换的本地实现，取代了之前依赖内部API服务的方式。

## 文件结构

```
token2audio/
├── __init__.py              # 模块初始化
├── local_token2audio.py     # 本地Token2Audio实现
├── flow_inference.py        # 音频解码器
├── cosyvoice/               # CosyVoice依赖模块
│   ├── llm/
│   ├── transformer/
│   ├── hifigan/
│   ├── flow/
│   └── ...
└── models/                  # 模型文件
    ├── config.yaml          # 模型配置
    ├── flow.pt              # Flow模型权重 (425MB)
    └── hift.pt              # HiFT模型权重 (78MB)
```

## 使用方法

### 基本使用

```python
from token2audio import LocalToken2Audio

# 初始化
token2audio = LocalToken2Audio(device="cuda")

# 转换audio tokens到音频文件
audio_tokens = ["<|audio_123|>", "<|audio_456|>", "<|audio_789|>"]
output_path = "output.wav"
result = token2audio.convert_tokens_to_audio(audio_tokens, output_path)

if result:
    print(f"音频已保存到: {result}")
```

### 在GLM4VoiceInference中使用

```python
from inference.inference import GLM4VoiceInference

# 初始化推理引擎
inference_engine = GLM4VoiceInference(
    model_path="your_model_path",
    lora_path="your_lora_path",
    token2audio_model_path=None,  # 使用默认的本地模型
    device="cuda"
)

# 执行推理
messages = [{"role": "user", "content": "Hello"}]
result = inference_engine.inference(messages)
```

## 依赖要求

主要依赖包已添加到项目的 `requirements.txt` 中：

- torch>=2.0.0
- torchaudio>=2.0.0
- transformers>=4.35.0
- hyperpyyaml>=1.2.0
- omegaconf>=2.3.0
- conformer>=0.3.0

## 模型文件

模型文件来自GLM-4-Voice官方发布：
- `config.yaml`: 模型配置文件
- `flow.pt`: Flow matching模型 (425MB)
- `hift.pt`: HiFT vocoder模型 (78MB)

## 特性

- **完全本地化**: 不依赖外部API服务
- **GPU加速**: 支持CUDA和CPU推理
- **兼容性**: 与原有GLM4VoiceInference接口完全兼容
- **可移植性**: 项目可以独立部署和运行

## 快速测试

使用提供的测试脚本验证功能：

```bash
python quick_test.py
```

## 注意事项

1. 确保有足够的GPU内存（建议至少8GB）
2. 首次运行会加载模型，需要一定时间
3. 生成的音频文件采样率为16kHz，格式为WAV