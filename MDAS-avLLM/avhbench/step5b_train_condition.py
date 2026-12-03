import os
import gc
import json
import torch
import warnings
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from avhbench.condition_scoring import cosine_score, mean_direction, question_states
warnings.filterwarnings("ignore")

# ===================== 1. 环境配置 =====================
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

torch.cuda.empty_cache()
gc.collect()

# 路径配置
LOCAL_MODEL_PATH = "/home/srt32/activation-steering/Qwen2.5-Omni-3B"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CONDITION_DATA_PATH = "/home/srt32/activation-steering/avh_condition_data_dev_2000_2200.json"
VECTOR_SAVE_PATH = "avh_condition_mean_cosine"
OPTIMAL_POINT_PATH = "optimal_condition_point_avh_mean_cosine.json"

# ===================== 4. 加载Qwen2.5-Omni模型 + 8bit兼容 =====================
from transformers import (
    Qwen2_5OmniForConditionalGeneration, 
    Qwen2_5OmniProcessor, 
    BitsAndBytesConfig
)
from activation_steering import SteeringVector

# 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    bnb_4bit_use_double_quant=False,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    llm_int8_enable_fp32_cpu_offload=True
)

# 加载模型
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    LOCAL_MODEL_PATH,
    dtype=torch.float16,
    device_map={"": 0},
    quantization_config=bnb_config,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
    local_files_only=True
)

# 修复8bit模型设备迁移方法
def no_op_to(self, *args, **kwargs):
    return self
model.to = no_op_to.__get__(model)
model.thinker.to = no_op_to.__get__(model.thinker)
model.thinker.model.to = no_op_to.__get__(model.thinker.model)

# ===================== 🔥 Qwen2.5专属配置字段补齐（解决核心报错） =====================
model.layers = model.thinker.model.layers
layer_num = len(model.layers)
# 手动补充 steering 库依赖的层数属性，适配Qwen2.5配置结构
model.config.num_hidden_layers = layer_num
model.config.n_layer = layer_num
model.config.hidden_size = 2048
model.config.model_type = "qwen2_5_omni"

model.disable_talker()
model.eval()

# ===================== 5. 加载Tokenizer =====================
processor = Qwen2_5OmniProcessor.from_pretrained(
    LOCAL_MODEL_PATH,
    trust_remote_code=True,
    use_fast=False,
    local_files_only=True
)
tokenizer = processor.tokenizer
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
tokenizer.model_max_length = 512
print("✅ Qwen2.5-Omni模型+Tokenizer加载完成，层数：", len(model.layers))

# ===================== 6. 训练AVH分类条件向量 =====================
print("\n===== 开始训练 音频/视频幻觉分类条件向量 =====")
with open(CONDITION_DATA_PATH, "r", encoding="utf-8") as f:
    condition_data = json.load(f)

audio_samples = []
video_samples = []
for pair in condition_data["train"]:
    audio_samples.append(pair["audio_driven_video_hallucination"].strip())
    video_samples.append(pair["video_driven_audio_hallucination"].strip())

print(f"样本统计：音频驱动{len(audio_samples)}条 | 视频驱动{len(video_samples)}条")

if not audio_samples or not video_samples:
    raise ValueError("Condition calibration requires nonempty audio- and visual-driven samples")

# Keep the existing candidate blocks and batch size.
layers = list(range(8, 18))
if max(layers) >= layer_num:
    raise ValueError("Condition calibration blocks exceed the model's decoder depth")


def collect_question_states(questions):
    collected = {layer: [] for layer in layers}
    for start in range(0, len(questions), 2):
        states = question_states(model, processor, questions[start:start + 2], layers)
        for layer in layers:
            collected[layer].append(states[layer].cpu())
    return {layer: torch.cat(batches, dim=0) for layer, batches in collected.items()}


audio_states = collect_question_states(audio_samples)
directions = {
    layer: mean_direction(audio_states[layer]).numpy() for layer in layers
}
vec = SteeringVector(
    model_type=model.config.model_type, directions=directions, explained_variances={}
)

# ===================== 7. 校准余弦阈值（仅验证集） =====================
print("\n===== 搜索最优层、阈值、方向参数 =====")
video_states = collect_question_states(video_samples[:150])
best_score = -1.0
# Signed cosine is in [-1, 1]. Preserve the original grid step of 0.001.
thresholds = torch.arange(-1000, 1001, dtype=torch.float32) / 1000
for layer in layers:
    audio_scores = cosine_score(audio_states[layer][:150], directions[layer])
    video_scores = cosine_score(video_states[layer], directions[layer])
    if not torch.isfinite(audio_scores).all() or not torch.isfinite(video_scores).all():
        raise ValueError(f"Non-finite cosine score at block {layer}")
    for direction in ("larger", "smaller"):
        if direction == "larger":
            positive = audio_scores[:, None] > thresholds
            negative = video_scores[:, None] > thresholds
        else:
            positive = audio_scores[:, None] < thresholds
            negative = video_scores[:, None] < thresholds
        tp, fp = positive.sum(dim=0), negative.sum(dim=0)
        fn = audio_scores.numel() - tp
        f1 = 2 * tp / (2 * tp + fp + fn)
        idx = f1.argmax().item()
        if f1[idx].item() > best_score:
            best_layer = layer
            best_threshold = round(thresholds[idx].item(), 3)
            best_direction = direction
            best_score = f1[idx].item()

vec.save(VECTOR_SAVE_PATH)
print(f"✅ 条件向量保存成功：{VECTOR_SAVE_PATH}.svec")
with open(OPTIMAL_POINT_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "best_layers": [best_layer],
        "best_threshold": best_threshold,
        "best_direction": best_direction,
        "best_f1_score": best_score,
        "score": "cosine_last_prompt_token_block_output",
    }, f, indent=2)

# ===================== 8. 结果输出 =====================
print("\n🎉 Qwen2.5模型训练&寻参全部完成")
print(f"最佳判定层：{best_layer}")
print(f"最优相似度阈值：{best_threshold:.4f}")
print(f"判定对比方向：{best_direction}")
print(f"综合匹配得分：{best_score:.4f}")
print(f"参数文件已写入：{OPTIMAL_POINT_PATH}")

# 显存清理
torch.cuda.empty_cache()
gc.collect()