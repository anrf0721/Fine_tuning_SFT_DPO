"""Build validated SFT datasets from automotive customer-service seeds."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SMOKE_FILE = ROOT / "data/v2/smoke/sft_train_smoke.jsonl"
TRAIN_DIR = ROOT / "data/v2/seeds/train"
VALIDATION_DIR = ROOT / "data/v2/seeds/validation"
SCHEMA_FILE = ROOT / "data/v2/tool_schemas.json"
OUTPUT_DIR = ROOT / "data/processed"
TRAIN_OUTPUT = OUTPUT_DIR / "sft_train.jsonl"
VALIDATION_OUTPUT = OUTPUT_DIR / "sft_validation.jsonl"
DATASET_INFO = ROOT / "LLaMA-Factory/data/dataset_info.json"

DEMO_SEED_ID = "cat4_booking_001"
DEMO_TOOL_NAME = "service_booking"
DEMO_ARGUMENTS = {
    "vehicle_id": "VIN_DEMO_001",
    "store_id": "STORE_DEMO_001",
    "preferred_date": "2026-09-01",
}

TONE_NAMES = ("precise", "urgent", "colloquial")
TONE_LABELS = {
    "precise": "精准陈述",
    "urgent": "急躁催促",
    "colloquial": "口语残缺",
}

TONE_TEMPLATES = {
    "precise": "您好，情况是：{scenario}。",
    "urgent": "我急着处理这个业务，{scenario}，请尽快告诉我怎么解决。",
    "colloquial": "{scenario}，那个，能帮忙看下吗？ 麻烦你了。"
}

FABRICATED_PATTERNS = (
    r"(已经为您确认|已为您确认|系统直接判定|系统已直接判定)",
    r"(我已查询到|我已经查询到|查询结果显示|系统查询显示)",
    r"(系统已经确认|系统已确认|平台已经确认|平台已确认)",
)
PROMISE_PATTERNS = (
    r"(一定|肯定|马上).{0,8}(赔偿|退款|免费更换|费用由我们承担)",
    r"(保证|肯定|一定).{0,8}(预约成功|有名额|能约上)",
)
UNSAFE_PATTER<|eos|>