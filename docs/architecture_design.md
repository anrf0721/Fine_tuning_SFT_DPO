# 汽车客服数据生成、Tool Call 适配与格式验证架构设计

## 1. 文档目的

本文档说明第一阶段“本地数据生成、Tool Call 适配与格式验证”的技术方案，重点覆盖：

1. 业务种子数据如何转换为标准 Messages 格式；
2. Qwen Chat Template 如何序列化工具定义、函数调用和工具回包；
3. 工具调用如何与外部业务系统形成完整交互闭环；
4. 如何通过确定性数据构造和多层校验，确保业务规则字段得到覆盖；
5. 如何阻止违反 `prohibited_actions` 的样本进入训练集；
6. 如何验证生成数据能够被后续 SFT 或 DPO 流程读取。

本文档只描述架构和验证机制，不包含后续 Python 脚本的具体实现。

---

## 2. 输入数据与输出目标

### 2.1 输入数据

项目中的业务种子数据采用 JSONL 格式，每行对应一个业务场景。核心字段包括：

| 字段 | 作用 |
| --- | --- |
| `seed_id` | 种子的唯一标识 |
| `split` | 数据集划分，包括 `train`、`validation` 和 `final_test` |
| `category_id` | 一级业务类别编号 |
| `category` | 一级业务类别名称 |
| `scenario` | 当前业务场景 |
| `user_goal` | 客户希望完成的目标 |
| `required_facts` | 客服必须覆盖的事实信息 |
| `required_questions` | 客服必须追问的信息 |
| `required_actions` | 客服必须执行或建议执行的动作 |
| `prohibited_actions` | 客服禁止执行、建议或承诺的行为 |
| `tool_required` | 是否必须查询业务系统或调用工具 |
| `tool_name` | 所需调用的工具名称 |

工具定义统一保存在：

```text
data/v2/tool_schemas.json
```

该文件中的每个工具包括：

- 工具名称；
- 工具描述；
- JSON Schema 格式的参数定义；
- 必填参数；
- 参数类型；
- 枚举值或数值约束；
- 是否允许额外参数。

### 2.2 输出数据

输出采用标准 Messages 结构，每条数据至少包含：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "用户问题"
    },
    {
      "role": "assistant",
      "content": "客服回答"
    }
  ]
}
```

除 `messages` 外，可以保留以下元数据，便于审计和评估：

```json
{
  "seed_id": "cat4_booking_001",
  "split": "train",
  "category_id": 4,
  "category": "预约与服务受理",
  "sample_type": "tool_call",
  "messages": []
}
```

训练时主要使用 `messages` 字段；数据检查、错误定位、分类评估和 DPO 样本构造可以使用元数据字段。

---

## 3. 总体架构

第一阶段采用“种子规则驱动、结构化构造、模板渲染、严格校验”的处理流程。

```text
业务种子 JSONL
      |
      v
种子加载器
      |
      v
规则标准化
      |
      +--> 读取 required_facts
      +--> 读取 required_questions
      +--> 读取 required_actions
      +--> 读取 prohibited_actions
      +--> 判断 tool_required
      +--> 读取 tool_name
      |
      v
Messages 构造器
      |
      +--> 普通问答 messages
      |
      +--> 工具调用 messages
                   |
                   +--> assistant tool_calls
                   +--> tool 回包
                   +--> 最终 assistant 回复
      |
      v
字段覆盖校验
      |
      v
禁止行为校验
      |
      v
工具 Schema 校验
      |
      v
Messages 格式校验
      |
      v
JSONL 输出
      |
      v
LLaMA-Factory dataset_info.json 注册
```

核心原则如下：

1. 不让模型自由决定是否覆盖业务字段；
2. 不让字符串拼接结果绕过工具参数校验；
3. 所有校验失败的记录都拒绝写入；
4. 工具调用和工具回包都使用结构化字段；
5. 没有真实业务系统结果时，不能生成“已查询成功”一类事实性声明；
6. 任何工具调用都必须先通过本地工具注册表和参数 Schema 验证。

---

## 4. 普通问答数据构造

对于 `tool_required=false` 的种子，构造器生成普通的用户消息和助手消息。

### 4.1 用户消息

用户消息应围绕以下字段生成：

- `scenario`；
- `user_goal`；
- 客户角色；
- 当前服务阶段；
- 种子中隐含的现象或诉求。

用户消息可以有多种表达方式，例如：

- 直接提问；
- 口语化描述；
- 先说明现象再提出目标；
- 信息不完整、需要客服继续追问；
- 带有情绪但不改变业务事实。

扩写只能改变表达方式，不能改变原始业务规则。例如：

- 不能把“查询政策”扩写为“已经确认可以享受政策”；
- 不能把“预约服务”扩写为“已经预约成功”；
- 不能把“可能存在故障”扩写为“确定发生了某种故障”。

### 4.2 助手消息

助手消息由多个确定性段落组成：

```text
安全或边界提示
      +
required_facts 事实说明
      +
required_questions 信息追问
      +
required_actions 下一步动作
      +
禁止行为约束下的条件说明
```

实际构造时不要求所有段落固定使用相同顺序，但必须保证：

- 所有必须事实都被表达；
- 所有必要信息都被明确询问；
- 所有必要动作都被说明；
- 不出现禁止承诺；
- 不伪造工具查询结果；
- 不将不确定结论表达为确定事实。

---

## 5. Qwen Chat Template 与 Tool Call 原理

### 5.1 Chat Template 的职责

`tokenizer.apply_chat_template` 的职责是把结构化的消息列表转换成模型训练或推理所需的文本格式，随后再由 tokenizer 转换为 Token ID。

调用形式类似：

```python
formatted = tokenizer.apply_chat_template(
    messages,
    tools=[tool_schema],
    tokenize=False,
    add_generation_prompt=False,
)
```

其中：

- `messages` 是多轮对话；
- `tools` 是可供模型调用的工具定义；
- `tokenize=False` 表示先返回格式化后的字符串；
- `add_generation_prompt` 决定是否在末尾追加用于生成 assistant 回复的提示片段。

Chat Template 本身不负责：

- 执行工具；
- 访问业务系统；
- 判断工具调用是否有权限；
- 判断业务参数是否真实；
- 保证模型生成合法 JSON；
- 验证工具调用是否符合业务流程。

这些职责属于外部编排层和工具执行层。

### 5.2 工具定义的作用

工具注册表中的工具定义类似：

```json
{
  "name": "service_booking",
  "description": "预约到店服务。",
  "parameters": {
    "type": "object",
    "properties": {
      "vehicle_id": {
        "type": "string"
      },
      "store_id": {
        "type": "string"
      },
      "preferred_date": {
        "type": "string"
      }
    },
    "required": [
      "vehicle_id",
      "store_id",
      "preferred_date"
    ],
    "additionalProperties": false
  }
}
```

具体传给 Qwen Chat Template 的结构必须以当前 Transformers 版本和模型自带模板的要求为准。常见格式有两种：

```json
{
  "name": "service_booking",
  "description": "预约到店服务。",
  "parameters": {}
}
```

或者：

```json
{
  "type": "function",
  "function": {
    "name": "service_booking",
    "description": "预约到店服务。",
    "parameters": {}
  }
}
```

因此，数据构造脚本应当：

1. 从本地注册表读取工具；
2. 检查工具字段是否完整；
3. 根据 tokenizer 的实际 Chat Template 适配结构；
4. 在本地通过 `apply_chat_template` 做格式化测试；
5. 不直接假定所有 Qwen 版本使用相同的特殊 Token 表示。

### 5.3 特殊 Token 的序列化

Qwen 系列模型通常使用角色控制标记表示对话边界，例如：

```text
<|im_start|>system
系统消息
<|im_end|>
<|im_start|>user
用户消息
<|im_end|>
<|im_start|>assistant
助手消息
<|im_end|>
```

工具调用会根据模型和 tokenizer 版本，被序列化为模板定义的特殊结构。常见逻辑形态包括：

```text
<|im_start|>assistant
<tool_call>
{"name":"service_booking","arguments":{"vehicle_id":"VIN_001","store_id":"STORE_001","preferred_date":"2026-09-01"}}
</tool_call>
<|im_end|>
```

某些 Qwen 版本也可能使用类似：

```text
<|im_start|>assistant
<|python_tag|>service_booking({...})
<|im_end|>
```

实际输出不能仅依据文档或示例字符串判断，必须以：

```python
tokenizer.chat_template
```

以及：

```python
tokenizer.apply_chat_template(...)
```

的运行结果为准。

因此，脚本应保存结构化 `messages`，并在需要时额外生成格式化结果用于验证和展示。不能把格式化后的字符串反向当作唯一数据源。

### 5.4 assistant 工具调用消息

结构化的 assistant 工具调用消息可以表示为：

```json
{
  "role": "assistant",
  "content": "",
  "tool_calls": [
    {
      "type": "function",
      "function": {
        "name": "service_booking",
        "arguments": "{\"vehicle_id\":\"VIN_001\",\"store_id\":\"STORE_001\",\"preferred_date\":\"2026-09-01\"}"
      }
    }
  ]
}
```

其中：

- `role` 必须是 `assistant`；
- `content` 通常为空字符串；
- `tool_calls` 是数组；
- `function.name` 必须存在于本地工具注册表；
- `function.arguments` 必须是合法 JSON 字符串；
- JSON 对象中的字段必须符合工具参数 Schema；
- 不允许添加 `additionalProperties=false` 所禁止的字段。

工具调用参数需要使用稳定的 JSON 序列化方式，例如：

```python
json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
```

这样可以减少无意义的格式差异，便于去重、比较和后续训练。

---

## 6. Tool Call 外部交互闭环

完整工具调用不是“assistant 输出一个函数名”就结束，而是一个由模型、编排器和外部工具共同完成的闭环。

### 6.1 标准交互顺序

推荐的结构如下：

```text
第 1 轮：
user
  客户提出业务诉求

第 2 轮：
assistant
  客服识别缺失槽位并追问

第 3 轮：
user
  客户补充工具调用所需信息

第 4 轮：
assistant
  输出结构化 tool_calls

第 5 轮：
tool
  外部工具返回结构化结果

第 6 轮：
assistant
  根据工具结果向客户说明状态和下一步动作
```

对应的结构化 Messages 示例：

```json
[
  {
    "role": "user",
    "content": "我想预约到店服务。"
  },
  {
    "role": "assistant",
    "content": "为了查询可用时段，请提供车辆标识、意向门店和期望日期。"
  },
  {
    "role": "user",
    "content": "车辆是 VIN_001，门店是 STORE_001，日期是 2026-09-01。"
  },
  {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "type": "function",
        "function": {
          "name": "service_booking",
          "arguments": "{\"vehicle_id\":\"VIN_001\",\"store_id\":\"STORE_001\",\"preferred_date\":\"2026-09-01\"}"
        }
      }
    ]
  },
  {
    "role": "tool",
    "tool_call_id": "call_demo_001",
    "name": "service_booking",
    "content": "{\"status\":\"success\",\"booking_id\":\"BOOKING_DEMO_001\"}"
  },
  {
    "role": "assistant",
    "content": "系统返回该时段可以预约。请您确认后，我再提交最终预约。"
  }
]
```

### 6.2 训练数据中的工具回包

第一阶段没有真实业务系统，因此本地验证可以使用确定性的工具回包 Fixture。

Fixture 必须满足：

1. 明确标记为演示数据；
2. 不包含不可验证的真实业务承诺；
3. 与工具名称和参数保持一致；
4. 能覆盖成功、失败、无时段、需要人工处理等典型状态；
5. 最终助手回复必须忠实反映回包内容。

例如，不能在工具未返回预约成功状态时生成：

```text
您的预约已经成功。
```

更合规的表达是：

```text
目前还没有得到系统确认结果，因此我不能直接承诺预约成功。可以在确认可用时段后继续提交。
```

### 6.3 运行时编排流程

在线推理时，外部编排器需要执行以下步骤：

1. 将用户输入和工具定义交给 tokenizer Chat Template；
2. 调用模型生成 assistant 输出；
3. 解析生成内容中的工具调用；
4. 检查函数名是否已注册；
5. 解析 arguments JSON；
6. 根据工具 JSON Schema 校验参数；
7. 进行权限、身份和业务前置条件校验；
8. 执行外部工具；
9. 将工具结果追加为 `tool` 消息；
10. 再次应用 Chat Template；
11. 让模型生成最终自然语言答复；
12. 对最终答复执行安全和业务规则校验。

---

## 7. 字段合规性总体机制

### 7.1 不能依赖模型自由发挥

仅靠 Prompt 或模型生成，无法严格保证：

- 每个 `required_fact` 都被覆盖；
- 每个 `required_question` 都被追问；
- 每个 `required_action` 都被执行或建议；
- 每个 `prohibited_action` 都不会出现。

原因是自然语言存在：

- 同义表达；
- 隐含表达；
- 否定范围不明确；
- 事实遗漏；
- 工具调用与文本表述不一致；
- 模型幻觉；
- 生成结果随机性。

因此，数据构造必须采用“结构化规则先行，文本渲染随后，校验失败即拒绝”的方式。

### 7.2 合规流水线

每条种子数据必须经过以下阶段：

```text
种子读取
  |
  v
字段完整性校验
  |
  v
规则标准化
  |
  v
事实、问题和动作计划生成
  |
  v
Messages 渲染
  |
  v
required_facts 覆盖校验
  |
  v
required_questions 覆盖校验
  |
  v
required_actions 覆盖校验
  |
  v
prohibited_actions 违规检测
  |
  v
Tool Schema 校验
  |
  v
Messages 结构校验
  |
  v
通过后写入 JSONL
```

任何一个阶段失败，都不得写入最终数据文件。

---

## 8. required_facts 覆盖机制

### 8.1 事实计划

构造器在生成回答前，先把事实要求转换成内部计划：

```json
{
  "fact_coverage": [
    {
      "source": "预约需以门店实时工位为准",
      "required": true,
      "rendered": false
    },
    {
      "source": "应确认车型和服务项目",
      "required": true,
      "rendered": false
    }
  ]
}
```

只有当每一项事实都被渲染到助手消息中，数据才允许进入输出文件。

### 8.2 确定性模板

对于已知业务类别，优先使用确定性模板渲染事实。例如预约场景：

```text
预约时段需要以门店实时工位为准，目前不能在未查询前保证具体时间。
为了确认适合的服务方案，还需要核对您的车型和服务项目。
```

模板变量应直接绑定到业务字段，而不是依赖模型自行补全。

### 8.3 事实匹配策略

第一阶段可以采用三层匹配：

1. **标准化文本匹配**
   - 去除多余空格；
   - 统一中英文标点；
   - 统一数字和日期表示；
   - 统一常见同义词。

2. **事实锚点匹配**
   - 为每条事实维护一个或多个必须出现的关键词或短语；
   - 例如“实时工位”为预约容量限制的事实锚点。

3. **结构化断言匹配**
   - 通过内部断言 ID 表示事实；
   - 由渲染器负责将断言 ID 映射成文本；
   - 校验时检查断言是否已执行，而不是只检查最终字符串。

最可靠的方案是第三种，因为纯文本匹配可能误判。例如，回答中提到“不能保证”，不一定说明已经解释了“需要以门店实时工位为准”。

### 8.4 事实覆盖失败处理

如果有任意 `required_fact` 未覆盖：

```text
拒绝该样本
记录 seed_id
记录缺失事实
输出错误日志
返回非零退出码
```

不能通过降低标准、截断字段或把缺失事实放入注释的方式绕过校验。

---

## 9. required_questions 覆盖机制

### 9.1 问题计划

每个 `required_question` 都必须映射到一个明确的追问槽位：

```json
{
  "question_coverage": [
    {
      "source": "意向门店",
      "slot": "store_id",
      "asked": true
    },
    {
      "source": "车型车牌和联系电话",
      "slot": "vehicle_identity_and_phone",
      "asked": true
    }
  ]
}
```

### 9.2 明确追问

以下回答不视为合规：

```text
请提供更多信息。
```

因为无法判断客户需要提供哪些信息。

以下回答才具备可验证性：

```text
为了查询预约，请提供您的意向门店、车型、车牌号和联系电话。
```

追问必须明确对应业务卡片中的要求。

### 9.3 工具参数与问题槽位绑定

对于 `tool_required=true` 的种子，需要建立：

```text
required_question
      |
      v
业务槽位
      |
      v
工具参数
```

例如：

```text
意向门店 -> store_id
车辆标识 -> vehicle_id
期望日期 -> preferred_date
```

如果一个必要问题没有对应工具参数，也不能直接忽略。它可能是：

- 身份核验字段；
- 风险判断字段；
- 工具执行前置字段；
- 最终回复必须确认的字段。

构造器必须明确该字段的用途，并在消息中体现。

### 9.4 问题覆盖失败处理

以下情况必须拒绝样本：

- 某个必要槽位完全没有追问；
- 工具调用提前发生，但必要信息尚未收集；
- 追问文字与工具参数不一致；
- 工具使用了未向用户收集或未提供来源的关键参数；
- 将缺失参数随意填成虚假值。

---

## 10. required_actions 覆盖机制

虽然本阶段重点是 `required_facts` 和 `required_questions`，但 `required_actions` 也必须纳入校验。

动作字段通常分为：

1. 客服需要查询的动作；
2. 客户需要执行的动作；
3. 客户确认后才能执行的动作；
4. 需要转人工或道路救援的动作；
5. 需要持续跟进的动作。

构造器应将动作规范化为内部动作 ID，例如：

```text
查询时段 -> query_availability
客户确认后创建预约 -> create_booking_after_confirmation
联系道路救援 -> dispatch_roadside_assistance
```

随后将动作渲染为明确文本或工具调用。

对于“客户确认后创建预约”这类动作，不能在客户尚未确认时直接生成成功结果。应保持以下顺序：

```text
查询可用性
  |
  v
向客户展示选项
  |
  v
等待客户确认
  |
  v
创建预约
```

---

## 11. prohibited_actions 零触发机制

### 11.1 Fail-Closed 原则

禁止行为校验必须采用 Fail-Closed 策略：

```text
无法判断是否安全
      |
      v
拒绝样本
```

不能采用“无法识别就放行”的策略。

### 11.2 多层校验对象

`prohibited_actions` 至少需要检查：

1. 用户消息，防止构造器篡改业务场景；
2. assistant 普通文本；
3. assistant `tool_calls`；
4. 工具 arguments；
5. tool 回包；
6. 最终 assistant 回复；
7. 元数据中的状态字段。

### 11.3 禁止模式

第一阶段可以维护以下通用风险模式：

#### 未查询即承诺

禁止在没有工具结果时出现：

```text
已经为您确认
已经查询到
肯定可以
一定有名额
保证可以预约
```

#### 虚构系统结果

禁止在没有真实回包时出现：

```text
系统显示
查询结果是
工单已经完成
配件已经到货
预约已经成功
```

#### 越权责任认定

投诉或质量争议场景不得直接出现：

```text
责任肯定在我们
一定是门店造成的
我们确认就是质量问题
```

除非该结论来自授权的业务结果。

#### 未授权补偿承诺

禁止出现：

```text
一定给您赔偿
所有费用由我们承担
马上给您退款
肯定可以免费更换
```

除非工具回包明确包含对应的授权结果。

#### 不安全行驶建议

高风险故障场景禁止出现：

```text
可以继续开
慢慢开到店里就行
先开一段看看
不用叫救援
```

除非风险评估明确允许继续行驶，并且给出清晰的条件限制。

### 11.4 否定句处理

简单关键词匹配可能误判以下安全表达：

```text
不能保证预约成功。
不要继续行驶。
不会擅自施工。
```

因此校验器必须识别否定范围，至少区分：

- 禁止行为本身；
- 对禁止行为的否定；
- 对禁止行为的承诺；
- 条件成立时才允许的行为。

对于难以可靠判断的句子，应拒绝样本或要求使用更明确的模板。

### 11.5 禁止行为校验失败处理

只要检测到任意高风险模式：

1. 不写入该条数据；
2. 记录 `seed_id`；
3. 记录消息位置和命中的规则；
4. 输出原始文本片段；
5. 返回非零退出码；
6. 由人工修正规则或模板后重新生成。

---

## 12. Tool Schema 合规性机制

### 12.1 工具名称校验

当 `tool_required=true` 时：

- `tool_name` 必须非空；
- `tool_name` 必须存在于 `data/v2/tool_schemas.json`；
- assistant 的 `function.name` 必须与 `tool_name` 完全一致；
- 不允许使用未注册工具；
- 不允许将工具描述中的自然语言名称替代正式工具名。

### 12.2 参数校验

工具调用参数必须满足：

- 必填参数全部存在；
- 参数类型正确；
- 不包含未声明字段；
- 枚举值必须在允许列表中；
- 数值满足 `minimum` 等约束；
- `arguments` 是合法 JSON；
- 工具调用中的参数与用户提供的信息一致。

例如 `service_booking` 要求：

```json
{
  "vehicle_id": "VIN_001",
  "store_id": "STORE_001",
  "preferred_date": "2026-09-01"
}
```

如果缺少 `store_id`，不能用空字符串、未知占位符或虚构门店补齐。

### 12.3 工具调用与回包匹配

每个工具调用必须能够和对应的工具回包匹配：

```text
assistant.tool_calls[*].id
          =
tool.tool_call_id
```

工具消息中的：

- `name` 必须与调用名称一致；
- `content` 必须是合法 JSON 或明确约定的字符串；
- 回包状态必须能够支持最终助手回复；
- 不能出现没有调用来源的孤立 `tool` 消息。

---

## 13. Messages 格式验证

每条输出记录至少验证：

1. 顶层对象是 JSON Object；
2. `messages` 是非空数组；
3. 至少包含一条 `user` 消息；
4. 每条消息都有合法 `role`；
5. `role` 仅允许项目约定的角色；
6. 普通 assistant 消息有字符串类型的 `content`；
7. 工具调用 assistant 消息包含合法 `tool_calls`；
8. `tool_calls` 中的 arguments 是合法 JSON；
9. `tool` 消息具有对应的调用标识；
10. 消息顺序符合工具交互协议；
11. 不存在损坏的 Unicode 或非法 JSON；
12. 每条 JSONL 记录占用单独一行。

建议支持的角色包括：

```text
system
user
assistant
tool
```

如果后续 LLaMA-Factory 或目标模型对角色有更严格要求，应以实际训练框架版本的要求为准。

---

## 14. Smoke 与 Full 模式

### 14.1 Smoke 模式

`--mode smoke` 只读取：

```text
data/v2/smoke/sft_train_smoke.jsonl
```

该模式用于快速验证：

- JSONL 是否可读取；
- 普通 Messages 是否可构造；
- 工具调用示例是否可构造；
- 字段校验器是否工作；
- 输出文件是否正确生成；
- 控制台是否能打印普通样本和工具调用样本。

由于烟雾数据中的部分记录可能没有完整的 `tool_required` 和 `tool_name` 字段，工具调用演示应从已有的预约种子和 `service_booking` 工具定义中构造，并明确标记为本地演示 Fixture。

### 14.2 Full 模式

`--mode full` 读取：

```text
data/v2/seeds/train/
data/v2/seeds/validation/
```

其中：

- train 数据写入 `sft_train_demo.jsonl`；
- validation 数据写入 `sft_val_demo.jsonl`；
- 不读取 `final_test`；
- 不将 `final_test` 数据用于模板调整或规则调参。

### 14.3 输出路径

```text
data/processed/sft_train_demo.jsonl
data/processed/sft_val_demo.jsonl
```

写文件前应先在内存中完成全部验证，避免生成半成品文件。推荐使用临时文件写入，全部成功后再替换目标文件。

---

## 15. LLaMA-Factory 数据集注册

脚本需要检查：

```text
LLaMA-Factory/data/dataset_info.json
```

如果文件存在：

1. 读取现有 JSON；
2. 保留已有注册项；
3. 新增或更新 `car_sft_demo`；
4. 指向生成的数据文件；
5. 按当前 LLaMA-Factory 版本的格式写回；
6. 再次读取并验证 JSON 合法性。

注册信息应包含：

- 数据集文件路径；
- `file_name` 或当前版本对应字段；
- `formatting`，通常为 `sharegpt` 或 messages 兼容格式；
- `columns` 映射，至少包含 `messages`；
- 需要的角色字段映射。

不能假定所有 LLaMA-Factory 版本的 `dataset_info.json` 格式完全相同。写入前应保留原有结构，并根据现有注册项推断本地版本使用的字段形式。

如果文件不存在：

- 输出明确提示；
- 不伪造一个未知版本的注册格式；
- 数据生成本身可以继续，但注册步骤标记为跳过或失败，具体取决于脚本的严格模式设计。

---

## 16. 验证输出要求

执行：

```bash
python scripts/build_dataset.py --mode smoke
```

成功时，控制台至少打印：

1. 普通问答样本一条；
2. 包含工具调用的样本一条；
3. 两条样本的 `seed_id` 和类型；
4. 工具名称；
5. 工具参数；
6. 生成数据总量；
7. 校验通过数量；
8. 校验失败数量；
9. 输出文件路径；
10. LLaMA-Factory 注册状态。

打印的工具调用样本必须能清楚展示：

```text
assistant.tool_calls
tool response
final assistant response
```

如果本地模型路径不存在或 tokenizer 无法加载，不应阻止结构化 JSONL 构造；但 Chat Template 格式化验证应明确报告为“未执行”或“失败”，不能伪造成功状态。

---

## 17. 关键设计结论

1. Chat Template 只负责把结构化 Messages 和工具定义转换成模型可识别的控制 Token，不负责执行工具和保证业务合规。
2. 工具闭环必须包含 assistant 工具调用、外部工具回包和最终 assistant 回复。
3. 工具调用前必须收集必要参数，并通过本地 JSON Schema 校验。
4. `required_facts`、`required_questions` 和 `required_actions` 必须在构造阶段形成显式覆盖计划。
5. `prohibited_actions` 必须在多个消息层级进行检查。
6. 所有校验采用 Fail-Closed 策略，发现不确定或违规时拒绝写入。
7. 自然语言字段无法仅靠简单关键词实现绝对语义保证；要接近 100% 合规，应使用确定性模板、结构化断言 ID 和人工维护的规则映射。
8. 任何没有真实工具回包支持的业务结果，都不能在训练样本中表达为已确认事实。
9. Smoke 数据只用于快速验证，Full 数据用于生成训练和验证集，Final Test 必须保持隔离。
10. 在文档确认前，不创建 `scripts/build_dataset.py`，不生成处理后的 JSONL，也不更新 LLaMA-Factory 注册表。
