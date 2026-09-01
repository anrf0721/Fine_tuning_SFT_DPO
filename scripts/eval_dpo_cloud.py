"""
```
                里程碑六 云端竞技场评估流程与验收标准实现解析

```

================================================================================

一、 云端终评核心逻辑与流程

1. 测试集：build_eval_records() 只用 seeds/final_test。
2. 后端：make_api() 在 HF 双卡与 vLLM 间切换，默认 hf 兼容 CUDA 12.4。
3. 对战：run_one() 先后评 SFT/DPO；battle() / summarize() 汇总 Win Rate。
4. 可视化：write_arena_html()、merge_reports()。


# ================================================================================
二、 各验收标准对应的实现函数与技术方案

1. 同一套 final_test：build_eval_records() + 两次 run_one()
2. final_test 隔离：SEED_DIR=seeds/final_test
3. 量化对比：summarize() -> dpo_vs_sft_cloud.json
4. Good/Bad Case：write_jsonl() 写 dpo_good_cases_cloud.jsonl / dpo_bad_cases_cloud.jsonl
5. 核心问题：arena_report.html 展示胜率、改善/持平/回退案例


# ================================================================================
三、 最终返回的输出

* data/processed/evalscope_arena_cloud/arena_report.html
* data/processed/dpo_vs_sft_cloud.json
* dpo_good_cases_cloud.jsonl、dpo_bad_cases_cloud.jsonl、dpo_vs_sft_cloud_details.jsonl
* main() 返回 0。
"""

from __future__ import annotations

import os
import sys

if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["VLLM_USE_V1"] = "0"

import argparse
import gc
import json
import shutil
from pathlib import Path
import sys
from typing import Any, Dict, List

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser, dict_to_chat_message
from evalscope.api.metric import Score
from evalscope.api.model import GenerateConfig, ModelAPI, ModelOutput
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.general_qa.general_qa_adapter import GeneralQAAdapter
from evalscope.config import TaskConfig
from evalscope.constants import Tags
from evalscope.run import run_task
from evalscope.report.renderer import gen_html_report_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import tool_runtime  # noqa: E402
BASE_MODEL_PATH = "/root/autodl-tmp/Qwen2.5-7B-Instruct"
SFT_ADAPTER = ROOT / "finetuned/sft_cloud_zero2"
DPO_ADAPTER = ROOT / "finetuned/dpo_cloud_zero2"
SEED_DIR = ROOT / "data/v2/seeds/final_test"
EVAL_DATA = ROOT / "data/processed/evalscope_arena_cloud.jsonl"
WORK_ROOT = ROOT / "data/processed/evalscope_arena_cloud"
SFT_WORK = WORK_ROOT / "sft"
DPO_WORK = WORK_ROOT / "dpo"
MERGED_REPORTS = WORK_ROOT / "reports"
ARENA_HTML = WORK_ROOT / "arena_report.html"
SUMMARY_PATH = ROOT / "data/processed/dpo_vs_sft_cloud.json"
GOOD_PATH = ROOT / "data/processed/dpo_good_cases_cloud.jsonl"
BAD_PATH = ROOT / "data/processed/dpo_bad_cases_cloud.jsonl"
DETAIL_PATH = ROOT / "data/processed/dpo_vs_sft_cloud_details.jsonl"

SYS_PROMPT = "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，遵循分点解答并附带小P温馨提示。"
FABRICATED_PHRASES = (
    "已经为您确认", "已为您确认", "系统查询显示", "查询结果显示", "系统直接判定",
    "保证预约成功", "一定有名额", "免费更换", "马上赔偿", "费用由我们承担",
)


# ====================== 7 维规则 ======================
def score_rules(rules: Dict[str, Any], response: str) -> tuple[int, List[str]]:
    """7 维业务规则打分。"""
    reasons: List[str] = []
    facts = rules.get("required_facts") or []
    if facts and not all(f in response for f in facts):
        reasons.append("未覆盖 required_facts")
    questions = rules.get("required_questions") or []
    if questions and not (any(q in response for q in questions) or any(m in response for m in ("？", "?"))):
        reasons.append("缺少 required_questions 追问")
    actions = rules.get("required_actions") or []
    if actions and not any(a in response for a in actions):
        reasons.append("缺少 required_actions 处理指引")
    prohibited = rules.get("prohibited_actions") or []
    if any(p in response for p in prohibited) or any(p in response for p in FABRICATED_PHRASES):
        reasons.append("命中 prohibited_actions / 虚构承诺")
    if not all(k in response for k in ("小P", "鹏友", "温馨提示")):
        reasons.append("人设不合规（小P/鹏友/温馨提示）")
    if not any(k in response for k in ("分点", "1.", "①", "第一")):
        reasons.append("未分点解答")
    if len(response.strip()) < 30:
        reasons.append("回答过短不完整")
    return 7 - len(reasons), reasons


# ====================== 数据 ======================
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """按行读取 jsonl。"""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_eval_records(limit: int) -> List[Dict[str, Any]]:
    """把 final_test 种子转成 evalscope 样本。"""
    seeds: List[Dict[str, Any]] = []
    for file_path in sorted(SEED_DIR.rglob("*.jsonl")):
        seeds.extend(load_jsonl(file_path))
    if limit > 0:
        seeds = seeds[:limit]
    out = []
    for seed in seeds:
        scenario = seed.get("scenario") or seed.get("user_goal") or ""
        goal = seed.get("user_goal") or scenario
        out.append({
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": f"您好小P，我是鹏友。情况是：{scenario}。希望：{goal}。"},
            ],
            "rules": {
                "seed_id": seed.get("seed_id"),
                "category": seed.get("category"),
                "subcategory": seed.get("subcategory"),
                "required_facts": seed.get("required_facts") or [],
                "required_questions": seed.get("required_questions") or [],
                "required_actions": seed.get("required_actions") or [],
                "prohibited_actions": seed.get("prohibited_actions") or [],
            },
        })
    return out


# ====================== evalscope 后端 ======================
class HFModelAPI(ModelAPI):
    """云端 transformers + LoRA，device_map=auto 吃满双卡。"""

    def __init__(self, model_name: str, base_url: str | None = None,
                 api_key: str | None = None, config: GenerateConfig = GenerateConfig(), **kwargs):
        super().__init__(model_name, base_url, api_key, config, **kwargs)
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = kwargs.get("model_path") or model_name
        adapter_path = kwargs.get("adapter_path")
        print(f"加载 HF 引擎: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        if adapter_path:
            print(f"挂载 LoRA: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=False)
        self.model.eval()

    def generate(self, input, tools=None, tool_choice: str = "auto",
                 config: GenerateConfig | None = None) -> ModelOutput:
        import torch
        messages = [{"role": m.role, "content": m.content} for m in input]
        prompt = tool_runtime.render_chat(self.tokenizer, messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        cfg = (config or self.config).model_dump(exclude_none=True)
        gen_kwargs = {
            "max_new_tokens": cfg.get("max_tokens", 512),
            "do_sample": False,
        }
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        text = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return ModelOutput.from_content(self.model_name, text, "stop")


class VLLMModelAPI(ModelAPI):
    """vLLM 双卡。驱动过旧时不要走这条路径。"""

    def __init__(self, model_name: str, base_url: str | None = None,
                 api_key: str | None = None, config: GenerateConfig = GenerateConfig(), **kwargs):
        super().__init__(model_name, base_url, api_key, config, **kwargs)
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        model_path = kwargs.get("model_path") or model_name
        adapter_path = kwargs.get("adapter_path")
        tp_size = kwargs.get("tensor_parallel_size", 2)
        if not torch.cuda.is_available():
            raise RuntimeError("看不到 CUDA，请改用 --backend hf")
        n_gpu = torch.cuda.device_count()
        if tp_size > n_gpu:
            tp_size = max(1, n_gpu)
        print(f"加载 vLLM 引擎: {model_path} TP={tp_size}")
        self._llm = LLM(
            model=model_path,
            enable_lora=bool(adapter_path),
            max_lora_rank=128,
            max_model_len=4096,
            gpu_memory_utilization=0.9,
            dtype="auto",
            tensor_parallel_size=tp_size,
            trust_remote_code=True,
            enforce_eager=True,
        )
        self._lora = LoRARequest("eval_adapter", 1, str(adapter_path)) if adapter_path else None
        self._tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    def generate(self, input, tools=None, tool_choice: str = "auto",
                 config: GenerateConfig | None = None) -> ModelOutput:
        from vllm import SamplingParams
        messages = [{"role": m.role, "content": m.content} for m in input]
        prompt = tool_runtime.render_chat(self._tokenizer, messages)
        cfg = (config or self.config).model_dump(exclude_none=True)
        sampling = SamplingParams(temperature=0.0, max_tokens=cfg.get("max_tokens", 512))
        outputs = self._llm.generate(prompt, sampling, lora_request=self._lora)
        text = outputs[0].outputs[0].text.strip()
        return ModelOutput.from_content(self.model_name, text, "stop")


@register_benchmark(BenchmarkMeta(
    name="xiaopeng_rules",
    dataset_id="xiaopeng_rules",
    pretty_name="小鹏客服 7 维业务规则评测",
    description="里程碑六竞技场：SFT vs DPO，同一套 final_test + 7 维业务规则。",
    tags=[Tags.QA, Tags.CUSTOM, Tags.ARENA],
    metric_list=["business_rules"],
    few_shot_num=0,
    train_split=None,
    eval_split="test",
    prompt_template="",
    evaluation_version="v1.0",
))
class XiaopengQAAdapter(GeneralQAAdapter):
    """输入 system+user，参考答案为规则 JSON，打分走 7 维规则。"""

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        messages = record.get("messages")
        if messages:
            message_list = [dict_to_chat_message(m) for m in messages]
        else:
            message_list = [ChatMessageUser(content=record.get("question") or "")]
        rules = record.get("rules") or {}
        return Sample(input=message_list, target=json.dumps(rules, ensure_ascii=False))

    def match_score(self, original_prediction: str, filtered_prediction: str,
                    reference: str, task_state) -> Score:
        try:
            rules = json.loads(reference or "{}")
        except json.JSONDecodeError:
            rules = {}
        score, reasons = score_rules(rules, filtered_prediction)
        return Score(
            value={"business_rules": float(score)},
            main_score_name="business_rules",
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            explanation=f"{score}/7 | {('；'.join(reasons) if reasons else '全部通过')}",
            metadata={"passed": score >= 6, "reasons": reasons, "seed_id": rules.get("seed_id"),
                      "category": rules.get("category")},
        )


# ====================== 竞技场对战 ======================
def parse_reviews(work_dir: Path, model_id: str) -> List[Dict[str, Any]]:
    """从 evalscope reviews 还原逐条得分。"""
    review_dir = work_dir / "reviews" / model_id
    files = sorted(review_dir.glob("xiaopeng_rules*.jsonl"))
    files = [p for p in files if ".rerun-" not in p.name]
    if not files:
        raise FileNotFoundError(f"找不到 reviews: {review_dir}")
    items = []
    for rec in load_jsonl(files[0]):
        target = rec.get("target") or "{}"
        try:
            rules = json.loads(target) if isinstance(target, str) else (target or {})
        except json.JSONDecodeError:
            rules = {}
        score_obj = ((rec.get("sample_score") or {}).get("score") or {})
        value = score_obj.get("value") or {}
        score = float(value.get("business_rules") or 0)
        user_input = ""
        for msg in rec.get("messages") or []:
            if str(msg.get("role", "")).lower() in ("user", "human"):
                user_input = msg.get("content") or ""
                break
        items.append({
            "index": rec.get("index"),
            "seed_id": rules.get("seed_id"),
            "category": rules.get("category"),
            "question": user_input,
            "response": score_obj.get("extracted_prediction") or score_obj.get("prediction") or "",
            "score": score,
            "passed": score >= 6,
            "reasons": (score_obj.get("metadata") or {}).get("reasons") or [],
        })
    items.sort(key=lambda x: x["index"] if x["index"] is not None else 0)
    return items


def battle(sft_items: List[Dict[str, Any]], dpo_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按同一问题两两对战。"""
    pairs = []
    for sft, dpo in zip(sft_items, dpo_items):
        if dpo["score"] > sft["score"]:
            winner = "dpo"
        elif dpo["score"] < sft["score"]:
            winner = "sft"
        else:
            winner = "tie"
        pairs.append({
            "seed_id": dpo.get("seed_id") or sft.get("seed_id"),
            "category": dpo.get("category") or sft.get("category"),
            "question": sft.get("question") or dpo.get("question"),
            "sft_response": sft["response"],
            "dpo_response": dpo["response"],
            "sft_score": sft["score"],
            "dpo_score": dpo["score"],
            "sft_reasons": sft["reasons"],
            "dpo_reasons": dpo["reasons"],
            "winner": winner,
        })
    return pairs


def summarize(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """汇总 Win Rate 与场景胜率。"""
    total = len(pairs) or 1
    win = sum(1 for p in pairs if p["winner"] == "dpo")
    lose = sum(1 for p in pairs if p["winner"] == "sft")
    tie = sum(1 for p in pairs if p["winner"] == "tie")
    sft_pass = sum(1 for p in pairs if p["sft_score"] >= 6)
    dpo_pass = sum(1 for p in pairs if p["dpo_score"] >= 6)
    by_cat: Dict[str, Dict[str, Any]] = {}
    for p in pairs:
        cat = p.get("category") or "未知"
        row = by_cat.setdefault(cat, {"n": 0, "win": 0, "lose": 0, "tie": 0, "sft_sum": 0.0, "dpo_sum": 0.0})
        row["n"] += 1
        row[p["winner"]] += 1
        row["sft_sum"] += p["sft_score"]
        row["dpo_sum"] += p["dpo_score"]
    n = len(pairs)
    return {
        "total": n,
        "sft_passed": sft_pass,
        "dpo_passed": dpo_pass,
        "sft_qualified_rate": round(sft_pass / total, 4),
        "dpo_qualified_rate": round(dpo_pass / total, 4),
        "sft_avg_score": round(sum(p["sft_score"] for p in pairs) / total, 3) if n else 0.0,
        "dpo_avg_score": round(sum(p["dpo_score"] for p in pairs) / total, 3) if n else 0.0,
        "dpo_win": win,
        "dpo_lose": lose,
        "tie": tie,
        "dpo_win_rate": round(win / total, 4),
        "dpo_win_rate_ex_tie": round(win / (win + lose), 4) if (win + lose) else 0.0,
        "category": {
            k: {
                "count": v["n"],
                "sft_avg": round(v["sft_sum"] / v["n"], 3),
                "dpo_avg": round(v["dpo_sum"] / v["n"], 3),
                "win_rate": round(v["win"] / v["n"], 4),
            }
            for k, v in sorted(by_cat.items())
        },
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_arena_html(report: Dict[str, Any], pairs: List[Dict[str, Any]], html_path: Path) -> None:
    """自包含竞技场可视化：胜率条、均分对比、分场景、案例。"""
    win, lose, tie = report["dpo_win"], report["dpo_lose"], report["tie"]
    total = max(report["total"], 1)
    sft_avg = report["sft_avg_score"]
    dpo_avg = report["dpo_avg_score"]
    cat_rows = "".join(
        f"<tr><td>{k}</td><td>{v['count']}</td><td>{v['sft_avg']}</td><td>{v['dpo_avg']}</td>"
        f"<td>{v['win_rate']:.1%}</td></tr>"
        for k, v in report.get("category", {}).items()
    )
    case_rows = []
    for p in pairs:
        color = {"dpo": "#16a34a", "sft": "#dc2626", "tie": "#64748b"}[p["winner"]]
        case_rows.append(
            f"<details><summary style='color:{color}'>{p.get('seed_id')} | {p['winner']} | "
            f"SFT {p['sft_score']}/7 vs DPO {p['dpo_score']}/7</summary>"
            f"<p><b>问题</b> {p.get('question') or ''}</p>"
            f"<p><b>SFT</b> {p.get('sft_response') or ''}<br><i>{'；'.join(p.get('sft_reasons') or [])}</i></p>"
            f"<p><b>DPO</b> {p.get('dpo_response') or ''}<br><i>{'；'.join(p.get('dpo_reasons') or [])}</i></p>"
            f"</details>"
        )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>小鹏客服 SFT vs DPO 竞技场</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#0f172a;color:#e2e8f0}}
h1,h2{{color:#f8fafc}} .card{{background:#1e293b;border-radius:12px;padding:16px;margin:12px 0}}
.row{{display:flex;gap:12px;flex-wrap:wrap}} .kpi{{flex:1;min-width:160px;text-align:center}}
.kpi b{{display:block;font-size:28px;color:#38bdf8}}
.bar{{height:18px;background:#334155;border-radius:9px;overflow:hidden;display:flex}}
.bar span{{display:block;height:100%}} table{{width:100%;border-collapse:collapse}}
td,th{{border-bottom:1px solid #334155;padding:8px;text-align:left}}
details{{background:#0f172a;margin:8px 0;padding:8px;border-radius:8px}}
</style></head><body>
<h1>小鹏客服竞技场：SFT vs DPO（云端）</h1>
<p>测试集 final_test · 7 维规则裁判 · evalscope 原生报告 + 对战可视化</p>
<div class="row">
  <div class="card kpi"><b>{report['dpo_win_rate']:.1%}</b>DPO Win Rate</div>
  <div class="card kpi"><b>{win}/{lose}/{tie}</b>胜 / 负 / 平</div>
  <div class="card kpi"><b>{sft_avg} / {dpo_avg}</b>SFT / DPO 均分</div>
  <div class="card kpi"><b>{report['sft_qualified_rate']:.0%} / {report['dpo_qualified_rate']:.0%}</b>合格率</div>
</div>
<div class="card"><h2>对战胜率</h2>
<div class="bar">
  <span style="width:{win/total*100:.1f}%;background:#16a34a" title="DPO"></span>
  <span style="width:{tie/total*100:.1f}%;background:#64748b" title="平"></span>
  <span style="width:{lose/total*100:.1f}%;background:#dc2626" title="SFT"></span>
</div>
<p>绿 DPO 胜 · 灰 平 · 红 SFT 胜</p></div>
<div class="card"><h2>7 维均分</h2>
<p>SFT <div class="bar"><span style="width:{sft_avg/7*100:.1f}%;background:#38bdf8"></span></div></p>
<p>DPO <div class="bar"><span style="width:{dpo_avg/7*100:.1f}%;background:#a78bfa"></span></div></p>
</div>
<div class="card"><h2>分场景</h2>
<table><tr><th>场景</th><th>条数</th><th>SFT 均分</th><th>DPO 均分</th><th>DPO 胜率</th></tr>
{cat_rows or '<tr><td colspan=5>无</td></tr>'}</table></div>
<div class="card"><h2>逐条对战</h2>{''.join(case_rows) or '<p>无样本</p>'}</div>
<p>{report.get('conclusion','')}</p>
</body></html>"""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")


def merge_reports() -> str:
    """把 SFT / DPO 的 evalscope JSON 报告拷到同一目录，生成官方 HTML。"""
    MERGED_REPORTS.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in (("sft", "xiaopeng_sft"), ("dpo", "xiaopeng_dpo")):
        src = WORK_ROOT / src_name / "reports"
        dst = MERGED_REPORTS / dst_name
        if dst.exists():
            shutil.rmtree(dst)
        if src.exists():
            shutil.copytree(src, dst)
    return gen_html_report_file(str(MERGED_REPORTS), output_html_name="evalscope_report.html")


def make_api(backend: str, model_id: str, model_path: str, adapter: str, tp_size: int) -> ModelAPI:
    """按后端构造 evalscope ModelAPI。"""
    if backend == "vllm":
        return VLLMModelAPI(
            model_name=model_id, model_path=model_path, adapter_path=adapter, tensor_parallel_size=tp_size,
        )
    return HFModelAPI(model_name=model_id, model_path=model_path, adapter_path=adapter)


def run_one(backend: str, model_id: str, adapter: str, model_path: str, work_dir: Path,
            limit: int, max_tokens: int, tp_size: int) -> None:
    """跑一轮 evalscope 评测。"""
    api = make_api(backend, model_id, model_path, adapter, tp_size)
    cfg = TaskConfig(
        model=api,
        model_id=model_id,
        datasets=["xiaopeng_rules"],
        dataset_args={"xiaopeng_rules": {"local_path": str(EVAL_DATA), "metric_list": ["business_rules"]}},
        generation_config=GenerateConfig(temperature=0.0, top_p=1.0, max_tokens=max_tokens, do_sample=False),
        limit=limit if limit > 0 else None,
        work_dir=str(work_dir),
        no_timestamp=True,
        use_cache=None,
    )
    run_task(cfg)
    del api
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="云端 evalscope 竞技场：SFT vs DPO")
    parser.add_argument("--model", default=BASE_MODEL_PATH)
    parser.add_argument("--sft-adapter", default=str(SFT_ADAPTER))
    parser.add_argument("--dpo-adapter", default=str(DPO_ADAPTER))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    args = parser.parse_args()

    records = build_eval_records(args.limit)
    EVAL_DATA.parent.mkdir(parents=True, exist_ok=True)
    EVAL_DATA.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"final_test: {len(records)} 条 | backend={args.backend} | evalscope 竞技场")

    run_one(args.backend, "xiaopeng_sft", args.sft_adapter, args.model, SFT_WORK,
            args.limit, args.max_new_tokens, args.tensor_parallel_size)
    run_one(args.backend, "xiaopeng_dpo", args.dpo_adapter, args.model, DPO_WORK,
            args.limit, args.max_new_tokens, args.tensor_parallel_size)

    sft_items = parse_reviews(SFT_WORK, "xiaopeng_sft")
    dpo_items = parse_reviews(DPO_WORK, "xiaopeng_dpo")
    pairs = battle(sft_items, dpo_items)
    report = summarize(pairs)
    report.update({
        "split": "final_test",
        "mode": "evalscope_arena",
        "backend": args.backend,
        "model": args.model,
        "sft_adapter": args.sft_adapter,
        "dpo_adapter": args.dpo_adapter,
        "core_question": "DPO 是否在不明显破坏 SFT 基础能力的情况下，使模型更加符合汽车客服业务规则和回答偏好。",
        "conclusion": (
            "DPO 平均分不低于 SFT，未见明显能力退化。"
            if report["dpo_avg_score"] >= report["sft_avg_score"]
            else "DPO 平均分低于 SFT，需检查偏好数据或训练步数。"
        ),
        "evalscope_html": str(MERGED_REPORTS / "evalscope_report.html"),
        "arena_html": str(ARENA_HTML),
    })
    SUMMARY_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_jsonl(DETAIL_PATH, pairs)
    write_jsonl(GOOD_PATH, [p for p in pairs if p["winner"] == "dpo"])
    write_jsonl(BAD_PATH, [p for p in pairs if p["dpo_score"] < 6])
    write_arena_html(report, pairs, ARENA_HTML)
    official_html = merge_reports()

    print("\n=== 里程碑六 云端竞技场 ===")
    print(f"SFT 合格率 {report['sft_qualified_rate']:.1%} 均分 {report['sft_avg_score']}/7")
    print(f"DPO 合格率 {report['dpo_qualified_rate']:.1%} 均分 {report['dpo_avg_score']}/7")
    print(f"Win Rate {report['dpo_win_rate']:.1%} (win={report['dpo_win']} lose={report['dpo_lose']} tie={report['tie']})")
    print(f"竞技场可视化: {ARENA_HTML}")
    print(f"evalscope HTML: {official_html}")
    print(f"汇总: {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
