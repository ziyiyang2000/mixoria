<div align="center">

# 🧩 MIXORIA

### 混合专家（MoE）路由实验室

[![CI](https://github.com/ziyiyang2000/mixoria/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/mixoria/actions/workflows/ci.yml)

**[打开实验室 →](https://ziyiyang2000.github.io/mixoria/)** · [English](README.md)

在浏览器里观察稀疏混合专家（Mixture-of-Experts）路由：Switch 风格的 top-`k` 门控、负载均衡辅助损失、token→专家分配热力图与专家利用率。

</div>

> Mixoria 是教学规模的稀疏语言模型：专家很少、字符级词表、短上下文。路由数学与前沿 MoE 大模型同属一族，但不是生产模型。

## 特性

- 稀疏 MoE 块：每个 token 只激活 top-`k` 专家
- Switch 辅助损失 `L_aux = α · E · Σ fᵢ Pᵢ`
- 路由显微镜：分配热力图、利用率、激活能量
- 浏览器内训练与损失曲线
- 中英双语界面，零运行时依赖
- 路由提示或生成提示中若有不在当前语料词表里的字符，会跳过这些字符并显示跳过的数量，而不再悄悄把路由提示换成语料文本

## 开发

```bash
npm ci
npm test
npm run dev
```

## 许可证

MIT © Ziyi Yang
