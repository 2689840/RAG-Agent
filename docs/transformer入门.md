# Transformer 架构入门

## 什么是 Transformer

Transformer 是 2017 年由 Google 团队在论文《Attention Is All You Need》中提出的深度学习架构。它完全基于注意力机制，摒弃了传统的循环神经网络（RNN）和卷积神经网络（CNN）结构。

Transformer 的核心思想是：序列中的每个元素都可以直接关注其他所有元素，不需要像 RNN 那样逐步传递信息。

## 自注意力机制

自注意力（Self-Attention）是 Transformer 的核心组件。它的工作流程如下：

1. 对于输入序列中的每个 token，生成三个向量：Query（查询）、Key（键）、Value（值）
2. 计算 Query 和所有 Key 的点积，得到注意力分数
3. 对注意力分数进行 softmax 归一化
4. 用归一化后的分数对 Value 进行加权求和

公式为：Attention(Q, K, V) = softmax(QK^T / √d_k) V

其中 d_k 是 Key 向量的维度，除以 √d_k 是为了防止点积值过大导致 softmax 梯度消失。

## 多头注意力

多头注意力（Multi-Head Attention）将自注意力并行运行多次，每个"头"学习不同的注意力模式。

比如 8 个头：有的头关注语法关系，有的头关注语义相似性，有的头关注位置信息。

最后将所有头的输出拼接起来，通过一个线性变换得到最终输出。

## 位置编码

由于自注意力本身没有位置信息（它对所有位置一视同仁），Transformer 通过位置编码（Positional Encoding）注入位置信息。

原始论文使用正弦和余弦函数生成位置编码：
- PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
- PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

后来的模型（如 RoPE、ALiBi）提出了更好的位置编码方案。

## 编码器和解码器

Transformer 的完整架构包含编码器（Encoder）和解码器（Decoder）两部分：

- 编码器：由多层相同的模块堆叠，每层包含多头自注意力和前馈网络
- 解码器：除了自注意力和前馈网络，还有一个交叉注意力层，用于关注编码器的输出

BERT 只使用编码器，GPT 只使用解码器，T5 使用完整的编码器-解码器结构。

## 前馈网络

每个 Transformer 层都包含一个前馈网络（FFN），通常是两层全连接网络：

FFN(x) = max(0, xW1 + b1)W2 + b2

中间层的维度通常是模型维度的 4 倍。比如模型维度是 768，中间层就是 3072。

## 残差连接和层归一化

每个子层（注意力或前馈网络）都有残差连接和层归一化：

output = LayerNorm(x + SubLayer(x))

残差连接帮助梯度流动，层归一化帮助训练稳定。

## Transformer 的优势

1. 并行计算：不像 RNN 需要逐步处理，Transformer 可以并行处理整个序列
2. 长距离依赖：自注意力可以直接建立任意两个位置的联系
3. 可扩展性：通过增加层数和维度可以有效提升性能
4. 通用性：同一架构可以用于 NLP、CV、语音等多个领域
