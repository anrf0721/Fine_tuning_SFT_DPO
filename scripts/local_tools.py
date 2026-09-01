#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
```
                本地真实工具执行器（部署用，不是评测金标）

```

================================================================================

一、 核心逻辑

* execute(name, arguments) 按 data/v2/tool_schemas.json 的工具名分发。
* 没有小鹏生产接口，用内存演示库返回结构化 JSON，但是走完整「模型调用 -> 执行 -> 回填」闭环。
* 每次调用写入 CALL_LOG，前端可展示。


# ================================================================================
二、 验收对应

* 模型发出 <tool_call> 后必须真正执行，而不是在回复里假装查过。
* 未知工具返回 error，不编造成功。


# ================================================================================
三、 输出

* execute() -> dict（写入 observation）
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

CALL_LOG: list[dict[str, Any]] = []

VEHICLES = {
    "VIN_000001": {"model": "小鹏G6", "city": "广州", "online": True, "warranty": "在保", "mileage": 18200},
    "VIN_000002": {"model": "小鹏G9", "city": "深圳", "online": True, "warranty": "在保", "mileage": 25600},
    "VIN_000003": {"model": "小鹏X9", "city": "武汉", "online": False, "warranty": "在保", "mileage": 9800},
}

STORES = {
    "广州": {"store_id": "STORE_GZ_01", "name": "广州小鹏官方授权服务中心", "slots": ["明天 10:00", "后天 14:00"]},
    "深圳": {"store_id": "STORE_SZ_01", "name": "深圳小鹏官方授权服务中心", "slots": ["明天 09:30", "周六 11:00"]},
    "武汉": {"store_id": "STORE_WH_01", "name": "武汉小鹏官方授权服务中心", "slots": ["后天 15:00"]},
}


def _vehicle(args: dict[str, Any]) -> dict[str, Any]:
    vid = str(args.get("vehicle_id") or "VIN_000001")
    row = dict(VEHICLES.get(vid) or {"model": "未知车型", "city": args.get("city") or "广州", "online": True, "warranty": "需核验", "mileage": 0})
    row["vehicle_id"] = vid
    return row


def _store(city: str) -> dict[str, Any]:
    return dict(STORES.get(city) or {"store_id": f"STORE_{city}", "name": f"{city}小鹏官方授权服务中心", "slots": ["需电话确认"]})


def execute(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """执行一次工具调用，返回可回填模型的 JSON。"""
    args = arguments if isinstance(arguments, dict) else {}
    car = _vehicle(args)
    city = str(args.get("city") or args.get("region") or car.get("city") or "广州")
    store = _store(city)
    tomorrow = (date.today() + timedelta(days=1)).isoformat()

    table: dict[str, dict[str, Any]] = {
        "vehicle_feature_query": {"supported": True, "feature": args.get("feature_name") or "XNGP", "note": "以当前软件版本为准"},
        "vehicle_binding_query": {"bound": True, "owner_verified": False, "need": "过户后需人工解绑原账号"},
        "vehicle_online_status": {"online": car["online"]},
        "vehicle_connectivity_status": {"connected": car["online"], "network": "4G" if car["online"] else "离线"},
        "vehicle_health_query": {"health": "正常", "alerts": []},
        "vehicle_security_status": {"locked": True, "alarm": False},
        "vehicle_account_capability": {"capability": args.get("capability") or "app_bind", "enabled": True},
        "service_booking": {"booking_id": "BK_DEMO_01", "store": store, "preferred_date": args.get("preferred_date") or tomorrow, "status": "待到店确认，未保证成功"},
        "service_history_query": {"records": [{"date": "2026-03-12", "item": "首保"}]},
        "service_package_query": {"packages": ["基础保养套餐", "空调滤芯套餐"]},
        "service_policy_query": {"topic": args.get("topic") or "保养政策", "summary": "保养周期以里程或时间先到为准"},
        "maintenance_due_query": {"due": car["mileage"] > 10000, "mileage": car["mileage"], "advice": "建议结合时间和里程判断"},
        "maintenance_policy_query": {"model": args.get("vehicle_model") or car["model"], "interval_km": 10000},
        "warranty_status_query": {"status": car["warranty"]},
        "warranty_policy_query": {"model": args.get("vehicle_model") or car["model"], "battery": "以购车合同为准"},
        "battery_warranty_query": {"battery_warranty": "在保（演示）"},
        "extended_warranty_query": {"available": True, "need_quote": True},
        "warranty_case_query": {"case_id": args.get("case_id"), "status": "处理中"},
        "recall_status_query": {"open_recall": False},
        "repair_intake_query": {"accepted": True, "need": "到店诊断，现场方案为准"},
        "repair_order_query": {"work_order_id": args.get("work_order_id") or "WO_DEMO", "status": "待进厂"},
        "repair_quote_query": {"quote_status": "未出正式报价", "note": "以服务中心估价单为准"},
        "repair_authorization": {"work_order_id": args.get("work_order_id"), "approved": args.get("approved"), "status": "已记录授权意向"},
        "repair_network_query": {"city": city, "stores": [store]},
        "repair_warranty_query": {"covered": "需到店核验"},
        "parts_inventory_query": {"part_name": args.get("part_name"), "in_stock": False, "eta_days": 3},
        "parts_price_query": {"part_name": args.get("part_name"), "price": "到店报价"},
        "parts_order_query": {"work_order_id": args.get("work_order_id"), "parts_status": "未下单"},
        "parts_trace_query": {"part_order_id": args.get("part_order_id"), "logistics": "无在途记录"},
        "bodyshop_booking": {"booking_id": "BODY_DEMO", "date": args.get("preferred_date") or tomorrow},
        "pickup_service_query": {"available": True, "store_id": args.get("store_id") or store["store_id"]},
        "mobile_service_query": {"city": city, "onsite": False, "advice": "该项目通常需到店"},
        "mobility_support_query": {"work_order_id": args.get("work_order_id"), "loaner": "需门店评估"},
        "roadside_assistance_dispatch": {"ticket": "RSA_DEMO", "location": args.get("location") or city, "eta_min": 40, "status": "已登记，待调度确认"},
        "roadside_or_insurance_query": {"vehicle_id": car["vehicle_id"], "advice": "先确认是否需要道路救援或保险定损"},
        "insurance_consult_booking": {"booking_id": "INS_DEMO", "date": args.get("preferred_date") or tomorrow},
        "insurance_policy_query": {"policy_number": args.get("policy_number"), "found": False, "need": "请提供保单号"},
        "complaint_case_create": {"case_id": "CMP_DEMO_01", "summary": args.get("issue_summary"), "status": "已建单待回访"},
        "complaint_case_query": {"case_id": args.get("case_id"), "status": "处理中"},
        "customer_followup_record": {"saved": True, "note": args.get("followup_note")},
        "customer_operation_query": {"campaign": "无进行中的定向活动（演示）"},
        "campaign_eligibility_query": {"eligible": False, "campaign_code": args.get("campaign_code")},
        "charging_benefit_query": {"region": args.get("region") or city, "benefit": "以 App 实时展示为准"},
        "charger_capability_query": {"vehicle_id": car["vehicle_id"], "compatible": True},
        "charger_survey_booking": {"survey_id": "CHG_DEMO", "address": args.get("address")},
        "ota_campaign_query": {"ota": "请在车机/App 查看是否有可安装版本"},
        "subscription_status_query": {"subscribed": True, "expire": "以账号页为准"},
        "digital_key_compatibility": {"phone_model": args.get("phone_model"), "compatible": "需核验机型与软件版本"},
        "dealer_service_query": {"city": city, "service_type": args.get("service_type"), "store": store},
        "dealer_policy_query": {"topic": args.get("policy_topic"), "summary": "以授权门店当期政策为准"},
        "consent_and_policy_query": {"policy_type": args.get("policy_type"), "summary": "授权与隐私政策请在 App 查看全文"},
        "communication_consent_update": {"channel": args.get("channel"), "consent": args.get("consent"), "updated": True},
        "privacy_incident_create": {"case_id": "PRIV_DEMO", "status": "已记录"},
        "payment_and_invoice_query": {"work_order_id": args.get("work_order_id"), "invoice": "未查询到待开票记录"},
        "regional_alert_query": {"city": city, "alerts": []},
    }

    if name not in table:
        result = {"ok": False, "error": f"未知工具: {name}", "arguments": args}
    else:
        result = {"ok": True, "tool": name, "vehicle": car, "source": "local_demo_store", **table[name]}
        result["disclaimer"] = "本地演示库结果，不是授权服务中心生产系统回包，不能作为已办理成功的凭证。"

    CALL_LOG.append({"name": name, "arguments": args, "result": result})
    return result
