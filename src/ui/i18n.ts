export type Lang = "en" | "zh";

const dict = {
  en: {
    tagline: "Mixture-of-Experts Routing Lab",
    tabRoute: "Routing",
    tabTrain: "Train",
    tabGenerate: "Generate",
    loading: "ready",
    corpus: "Corpus",
    experts: "Experts",
    topk: "Top-k",
    aux: "Aux loss coef",
    prompt: "Prompt / context",
    runForward: "Run forward",
    layer: "Layer",
    assignment: "Token → expert assignment",
    assignmentHint:
      "Each row is a token, each column an expert. Colour intensity is the router probability. Outlined cells are the top-k experts that actually ran.",
    utilisation: "Expert utilisation",
    utilHint:
      "Bars show the fraction of tokens whose top-1 expert is that expert. Dashed line is the uniform 1/E target.",
    energy: "Expert activation energy",
    energyHint:
      "Mean absolute output magnitude of each expert on the tokens it received — a crude specialisation signal.",
    metrics: "Routing metrics",
    entropy: "Router entropy",
    imbalance: "Load imbalance (CV)",
    auxLoss: "Auxiliary loss",
    ceLoss: "Cross-entropy",
    params: "Parameters",
    trainBtn: "Train steps",
    steps: "Steps",
    lr: "Learning rate",
    lossCurve: "Loss curves",
    lossHint:
      "Solid: total loss. Dashed: CE. Dotted: aux. Training uses an exact LM-head CE gradient plus Switch-style router updates.",
    generateBtn: "Generate",
    temperature: "Temperature",
    maxTokens: "Max tokens",
    output: "Output",
    footer:
      "Mixoria is a teaching-scale Mixture-of-Experts transformer (sparse LLM architecture). A handful of experts, character tokens, tiny context — the same routing maths used in frontier MoE models, not a production LLM.",
    stories: "Tiny stories",
    code: "Python snippets",
    names: "Invented names",
    skippedChars: "Skipped {n} character(s) that are not in this corpus vocabulary.",
    skippedTooShort: "Fewer than 2 characters remain in the vocabulary, so the routing view was not updated.",
    skippedFallback:
      "The prompt has no characters in this corpus vocabulary, so generation starts from the first vocabulary character.",
  },
  zh: {
    tagline: "混合专家路由实验室",
    tabRoute: "路由",
    tabTrain: "训练",
    tabGenerate: "生成",
    loading: "就绪",
    corpus: "语料",
    experts: "专家数",
    topk: "Top-k",
    aux: "辅助损失系数",
    prompt: "提示 / 上下文",
    runForward: "前向计算",
    layer: "层",
    assignment: "Token → 专家分配",
    assignmentHint:
      "每一行是一个 token，每一列是一个专家。颜色深浅表示路由器概率。描边的格子是实际被选中的 top-k 专家。",
    utilisation: "专家利用率",
    utilHint: "柱高表示以该专家为 top-1 的 token 占比。虚线是均匀负载 1/E。",
    energy: "专家激活能量",
    energyHint: "每个专家在其收到的 token 上的平均绝对输出幅度——粗略的专长信号。",
    metrics: "路由指标",
    entropy: "路由熵",
    imbalance: "负载不均衡 (CV)",
    auxLoss: "辅助损失",
    ceLoss: "交叉熵",
    params: "参数量",
    trainBtn: "训练若干步",
    steps: "步数",
    lr: "学习率",
    lossCurve: "损失曲线",
    lossHint:
      "实线：总损失。虚线：CE。点线：辅助损失。训练对 LM head 使用精确 CE 梯度，并对路由器施加 Switch 风格更新。",
    generateBtn: "生成",
    temperature: "温度",
    maxTokens: "最大 token 数",
    output: "输出",
    footer:
      "Mixoria 是教学规模的混合专家（MoE）Transformer（稀疏大语言模型架构）。专家数量很少、字符级词表、短上下文——路由数学与前沿 MoE 相同，但不是生产级 LLM。",
    stories: "微型故事",
    code: "Python 片段",
    names: "虚构名字",
    skippedChars: "已跳过 {n} 个不在当前语料词表中的字符。",
    skippedTooShort: "词表中剩余的字符少于 2 个，路由视图未更新。",
    skippedFallback: "提示词里没有当前语料词表中的字符，生成从词表的第一个字符开始。",
  },
} as const;

export type I18nKey = keyof typeof dict.en;

export function t(lang: Lang, key: I18nKey): string {
  return dict[lang][key];
}

export function applyLang(lang: Lang): void {
  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n as I18nKey;
    if (key && key in dict.en) el.textContent = t(lang, key);
  });
}
