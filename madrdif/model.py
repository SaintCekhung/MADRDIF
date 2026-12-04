"""MADRDIF model and its temporal, spatial, and fusion layers."""

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from . import MODEL_VARIANTS

__all__ = ["MADRDIF"]


@dataclass(frozen=True)
class _EncoderConfig:
    history_steps: int = 25
    output_steps: int = 25
    sampled_nodes: int = 157
    residual_channels: int = 32
    dilation_channels: int = 32
    blocks: int = 3
    layers_per_block: int = 2
    dropout: float = 0.1
    graph_order: int = 2
    graph_top_k: int = 10
    use_frequency_reliability_gate: bool = True
    frequency_reliability_blend: float = 0.5
    frequency_gate_init: float = 0.04
    use_observed_prefill: bool = True
    feed_forward_dim: int = 256
    attention_heads: int = 4

    @property
    def num_layers(self) -> int:
        return self.blocks * self.layers_per_block


class _NodeConvolution(nn.Module):
    """最基础的一阶图传播。

    输入x为[B,C,N,T]。二维图表示整个Batch共享同一张图，三维图表示每个
    样本拥有自己的图；输出仍保持[B,C,N,T]，只是每个节点聚合了邻居信息。
    """

    def forward(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        """按图的边权聚合邻居节点特征。"""
        if graph.dim() == 3:
            return torch.einsum("bcvl,bvw->bcwl", x, graph).contiguous()
        return torch.einsum("bcvl,vw->bcwl", x, graph).contiguous()


class _PointwiseLinear(nn.Module):
    """使用1x1卷积在线性组合通道，不改变节点数和时间长度。

    ``mlp`` 对应已归档的 MADRDIF 权重键。
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.mlp = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """只变换通道维，节点维和时间维保持不变。"""
        return self.mlp(x)


class _DiffusionProjection(nn.Module):
    """Initialize the shared graph projection in checkpoint-compatible order."""

    def __init__(self, in_channels, out_channels, dropout, order):
        super().__init__()
        self.nconv = _NodeConvolution()
        self.support_len = 4
        self.order = order
        self.dropout = dropout
        self.mlp = _PointwiseLinear((order * self.support_len + 1) * in_channels, out_channels)
        # Preserve the initialization sequence of the verified MADRDIF runs.
        nn.Conv2d(in_channels + 1 + self.support_len, self.support_len, kernel_size=(1, 1))


class _DynamicLatentGraph(nn.Module):
    """根据当前层隐藏特征构造隐空间动态图。

    每个节点的通道和时间特征先被展平，再映射成Query与Key；标准化后的
    点积相似度描述节点间潜在联系，可以补充道路物理图中不存在的相关性。
    """

    def __init__(self, time_steps: int, channels: int) -> None:
        super().__init__()
        self.d_k = 32
        flattened_dim = time_steps * channels
        self.W_Q = nn.Linear(flattened_dim, self.d_k, bias=False)
        self.W_K = nn.Linear(flattened_dim, self.d_k, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入[B,C,N,T]，输出当前Batch共享的[N,N]隐空间图。"""
        batch_size, channels, nodes, time_steps = x.shape
        flattened = x.permute(0, 2, 3, 1).reshape(batch_size, nodes, -1)
        query = self.W_Q(flattened)
        key = self.W_K(flattened)
        query = (query - query.mean(dim=-1, keepdim=True)) / (
            query.std(dim=-1, keepdim=True) + 1e-6
        )
        key = (key - key.mean(dim=-1, keepdim=True)) / (
            key.std(dim=-1, keepdim=True) + 1e-6
        )
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.d_k)
        return torch.softmax(scores.sum(dim=0), dim=-1)


class _SpatialAttention(nn.Module):
    """节点维度的空间多头注意力。

    这里把每个节点的完整时间序列投影为Query、Key和Value，并在节点维计算
    注意力，从而捕捉图结构之外的全局空间相关性。命名和计算顺序保持旧权重兼容。
    """

    def __init__(
        self,
        time_steps: int,
        channels: int,
        key_dim: int = 32,
        value_dim: int = 32,
        heads: int = 3,
    ) -> None:
        super().__init__()
        self.in_dim = time_steps
        self.d_k = key_dim
        self.d_v = value_dim
        self.n_heads = heads
        self.channel = channels
        self.W_Q = nn.Linear(time_steps, key_dim * heads, bias=False)
        self.W_K = nn.Linear(time_steps, key_dim * heads, bias=False)
        self.W_V = nn.Linear(time_steps, value_dim * heads, bias=False)
        self.fc = nn.Linear(heads * value_dim, time_steps, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在节点之间执行三头注意力，输入输出均为[B,C,N,T]。"""
        batch_size = x.size(0)
        query = self.W_Q(x).view(
            batch_size, self.channel, -1, self.n_heads, self.d_k
        ).transpose(2, 3)
        key = self.W_K(x).view(
            batch_size, self.channel, -1, self.n_heads, self.d_k
        ).transpose(2, 3)
        value = self.W_V(x).view(
            batch_size, self.channel, -1, self.n_heads, self.d_v
        ).transpose(2, 3)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.d_k)
        context = torch.matmul(torch.softmax(scores, dim=3), value)
        context = context.transpose(2, 3).reshape(
            batch_size, self.channel, -1, self.n_heads * self.d_v
        )
        return F.layer_norm(self.fc(context) + x, (self.in_dim,))


class _AttentionLayer(nn.Module):
    """标准多头自注意力的核心层，在指定序列维上计算全局依赖。"""

    def __init__(self, model_dim: int, num_heads: int) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """把通道拆成多个注意力头，计算缩放点积注意力后重新拼接。"""
        batch_size = x.shape[0]
        query = torch.cat(torch.split(self.FC_Q(x), self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(self.FC_K(x), self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(self.FC_V(x), self.head_dim, dim=-1), dim=0)
        scores = query @ key.transpose(-1, -2) / math.sqrt(self.head_dim)
        output = torch.softmax(scores, dim=-1) @ value
        output = torch.cat(torch.split(output, batch_size, dim=0), dim=-1)
        return self.out_proj(output)


class _TemporalSelfAttention(nn.Module):
    """对每个节点单独执行时间自注意力。

    它与膨胀卷积分工：卷积提取局部周期变化，时间注意力捕捉25个时间步内的
    全局依赖；残差连接、前馈网络和LayerNorm用于稳定深层训练。
    """

    def __init__(
        self, model_dim: int, feed_forward_dim: int, num_heads: int, dropout: float = 0
    ) -> None:
        super().__init__()
        self.attn = _AttentionLayer(model_dim, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将[B,C,N,T]临时变为[B,N,T,C]做时间注意力，再恢复原维度。"""
        value = x.permute(0, 2, 3, 1)
        value = self.ln1(value + self.dropout1(self.attn(value)))
        value = self.ln2(value + self.dropout2(self.feed_forward(value)))
        return value.permute(0, 3, 1, 2)


class _ChannelAttention(nn.Module):
    """SE通道注意力，对不同隐藏通道进行自适应增强或抑制。"""

    def __init__(self, channels: int, ratio: int = 4) -> None:
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // ratio, bias=False),
            nn.ReLU(),
            nn.Linear(channels // ratio, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """全局池化得到通道权重，并广播回所有节点和时间位置。"""
        batch_size, channels, _, _ = x.shape
        weights = self.fc(self.avgpool(x).view(batch_size, channels))
        return x * weights.view(batch_size, channels, 1, 1)


class _ChompTime(nn.Module):
    """裁掉因因果膨胀卷积右侧Padding产生的多余时间位置。"""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """保持卷积前后的时间长度一致。"""
        return x[..., : -self.size].contiguous()


def keep_top_k(graph: torch.Tensor, k: int) -> torch.Tensor:
    """为每个样本、每个节点只保留权重最大的k条出边。

    稀疏化可以去除频域图中的弱相关边。加入微小随机噪声，
    用于打破数值相同时的Top-K并列；它也是旧代码重新评估略有波动的来源。
    """

    masks = []
    for sample_graph in graph:
        mask = torch.zeros_like(sample_graph)
        _, indices = (sample_graph + torch.rand_like(sample_graph) * 0.01).topk(k, 1)
        masks.append(mask.scatter_(1, indices, 1.0))
    return graph * torch.stack(masks, dim=0)


class _StateAwareMultiGraphConv(nn.Module):
    """State-aware dynamic routing over four spatial graph experts.

    The layer reuses the graph-convolution projection from an existing
    observation-aware layer.  Its router scores each support from the current
    node state, temporal trend/volatility, candidate-message agreement and
    observed-neighbour reachability.  A zero-initialized scorer makes all graph
    scales exactly one at initialization, starting from equal graph scales.
    """

    def __init__(self, diffusion_layer: nn.Module, channels: int, hidden: int = 8) -> None:
        super().__init__()
        self.nconv = diffusion_layer.nconv
        self.mlp = diffusion_layer.mlp
        self.support_len = diffusion_layer.support_len
        self.order = diffusion_layer.order
        self.dropout = diffusion_layer.dropout

        self.state_projection = nn.Conv2d(3 * channels, hidden, kernel_size=(1, 1))
        self.message_projection = nn.Conv2d(channels, hidden, kernel_size=(1, 1))
        self.shared_expert_scorer = nn.Sequential(
            nn.Conv2d(2 * hidden + 4, 16, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=(1, 1)),
        )
        nn.init.zeros_(self.shared_expert_scorer[-1].weight)
        nn.init.zeros_(self.shared_expert_scorer[-1].bias)
        self.support_bias = nn.Parameter(torch.zeros(self.support_len))
        # sigmoid(-2.2) ~= 0.10: routing begins as a conservative residual.
        self.router_strength = nn.Parameter(torch.tensor(-2.2))
        self.last_route_weights = None

    def forward(self, x, supports, support_reachability):
        if len(supports) != self.support_len:
            raise ValueError(
                f"Expected {self.support_len} graph supports, got {len(supports)}"
            )

        level = x.mean(dim=-1, keepdim=True)
        if x.size(-1) > 1:
            trend = (x[..., 1:] - x[..., :-1]).mean(dim=-1, keepdim=True)
        else:
            trend = torch.zeros_like(level)
        volatility = x.std(dim=-1, unbiased=False, keepdim=True)
        state_embedding = self.state_projection(torch.cat((level, trend, volatility), dim=1))
        node_volatility = volatility.mean(dim=1, keepdim=True)

        first_order_messages = []
        route_logits = []
        for support_idx, graph in enumerate(supports):
            message = self.nconv(x, graph)
            first_order_messages.append(message)
            message_embedding = self.message_projection(message.mean(dim=-1, keepdim=True))
            agreement = F.cosine_similarity(
                state_embedding, message_embedding, dim=1, eps=1e-6
            ).unsqueeze(1)
            discrepancy = (state_embedding - message_embedding).abs().mean(
                dim=1, keepdim=True
            )
            reachability = support_reachability[:, support_idx : support_idx + 1]
            route_features = torch.cat(
                (
                    state_embedding,
                    message_embedding,
                    reachability,
                    agreement,
                    discrepancy,
                    node_volatility,
                ),
                dim=1,
            )
            route_logits.append(self.shared_expert_scorer(route_features))

        route_logits = torch.cat(route_logits, dim=1)
        route_logits = route_logits + self.support_bias.view(1, -1, 1, 1)
        route_weights = torch.softmax(route_logits, dim=1)
        self.last_route_weights = route_weights.detach()
        route_delta = self.support_len * route_weights - 1.0
        route_strength = torch.sigmoid(self.router_strength)

        messages = [x]
        for support_idx, (graph, first_message) in enumerate(
            zip(supports, first_order_messages)
        ):
            scale = 1.0 + route_strength * route_delta[:, support_idx : support_idx + 1]
            message = first_message * scale
            messages.append(message)
            for _ in range(2, self.order + 1):
                message = self.nconv(message, graph) * scale
                messages.append(message)

        output = self.mlp(torch.cat(messages, dim=1))
        return F.dropout(output, self.dropout, training=self.training)


class _FixedGraphFusion(nn.Module):
    """Keep graph supports and projection, remove explicit graph routing."""

    def __init__(self, routed_layer):
        super().__init__()
        self.nconv = routed_layer.nconv
        self.mlp = routed_layer.mlp
        self.order = routed_layer.order
        self.dropout = routed_layer.dropout

    def forward(self, x, supports, support_reachability):
        del support_reachability
        messages = [x]
        for graph in supports:
            propagated = self.nconv(x, graph)
            messages.append(propagated)
            for _ in range(2, self.order + 1):
                propagated = self.nconv(propagated, graph)
                messages.append(propagated)
        return F.dropout(self.mlp(torch.cat(messages, dim=1)), self.dropout, training=self.training)


class _SpatioTemporalEncoder(nn.Module):
    """Encode the input and read out one speed feature per depth."""

    def __init__(self, config: _EncoderConfig) -> None:
        super().__init__()
        if not 0.0 <= config.frequency_reliability_blend <= 1.0:
            raise ValueError("frequency_reliability_blend must be in [0, 1]")
        self.config = config
        self.blocks = config.blocks
        self.layers = config.layers_per_block
        self.num_st_layers = config.num_layers
        self.subgraph_size = config.graph_top_k
        self.fft_len = config.output_steps // 2 + 1
        self.emb = 10
        self.hidden_emb = 30

        residual_channels = config.residual_channels
        dilation_channels = config.dilation_channels

        # 时段和星期嵌入
        self.T_i_D_emb = nn.Parameter(torch.empty(288, 24), requires_grad=False)
        self.D_i_W_emb = nn.Parameter(torch.empty(7, 24), requires_grad=False)
        nn.init.xavier_uniform_(self.T_i_D_emb)
        nn.init.xavier_uniform_(self.D_i_W_emb)

        # 频域图模块：将13个FFT幅值映射到10维，再和48维时间信息融合。
        self.Ex1 = nn.Parameter(torch.randn(self.fft_len, self.emb))
        self.Wxabs = nn.Parameter(torch.randn(self.hidden_emb, self.hidden_emb))
        self.linear_adp = nn.Linear(self.emb + 48, self.hidden_emb)
        self.drop = nn.Dropout(p=0.3)

        # 创新阶段一：联合统计先验和轻量MLP估计每个节点的频谱可靠性。
        # 参数名保留历史权重键。
        self.freq_reliability = nn.Sequential(
            nn.Linear(self.fft_len, self.emb),
            nn.ReLU(),
            nn.Linear(self.emb, 1),
            nn.Sigmoid(),
        )
        self.noise_gate_strength = nn.Parameter(
            torch.full((1,), config.frequency_gate_init)
        )

        # 输入投影：把单通道速度映射为32维隐藏表示。
        self.start_conv = nn.Conv2d(1, residual_channels, kernel_size=(1, 1))

        # 六层时空主干所需的模块列表；相同下标表示属于同一个时空层。
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.pointwise1 = nn.ModuleList()
        self.pointwise2 = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.dgl = nn.ModuleList()
        self.gconv = nn.ModuleList()
        self.se = nn.ModuleList()
        self.attention = nn.ModuleList()
        self.tattn = nn.ModuleList()
        self.fcg = nn.ModuleList()
        self.fc = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.chomp = nn.ModuleList()

        receptive_field = 1
        total_time_len = 0
        for _ in range(config.blocks):
            additional_scope = 1
            dilation = 1
            for _ in range(config.layers_per_block):
                padding = dilation
                # 深度可分离膨胀卷积的Filter分支，提取局部时间模式。
                self.filter_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        residual_channels,
                        kernel_size=(1, 2),
                        dilation=(1, dilation),
                        padding=(0, padding),
                        groups=residual_channels,
                    )
                )
                # Gate分支经过Sigmoid后控制哪些局部时间信息可以通过。
                self.gate_convs.append(
                    nn.Conv2d(
                        residual_channels,
                        residual_channels,
                        kernel_size=(1, 2),
                        dilation=(1, dilation),
                        padding=(0, padding),
                        groups=residual_channels,
                    )
                )
                self.pointwise1.append(
                    nn.Conv2d(residual_channels, dilation_channels, kernel_size=(1, 1))
                )
                self.pointwise2.append(
                    nn.Conv2d(residual_channels, dilation_channels, kernel_size=(1, 1))
                )
                self.chomp.append(_ChompTime(padding))
                # 局部卷积与全局时间注意力融合后，再做通道增强。
                self.se.append(_ChannelAttention(dilation_channels))
                self.tattn.append(
                    _TemporalSelfAttention(
                        dilation_channels,
                        config.feed_forward_dim,
                        config.attention_heads,
                    )
                )
                self.fcg.append(
                    nn.Conv2d(2 * dilation_channels, dilation_channels, kernel_size=(1, 1))
                )
                # 每一层都根据当前隐藏状态重新生成一张隐空间动态图。
                self.dgl.append(
                    _DynamicLatentGraph(config.history_steps, dilation_channels)
                )
                # 创新模块：在四种图支撑上执行观测感知扩散图卷积。
                self.gconv.append(
                    _DiffusionProjection(
                        dilation_channels,
                        residual_channels,
                        config.dropout,
                        order=config.graph_order,
                    )
                )
                # 与图卷积分支并行的全局空间注意力分支。
                self.attention.append(
                    _SpatialAttention(config.history_steps, dilation_channels)
                )
                self.fc.append(
                    nn.Conv2d(2 * dilation_channels, dilation_channels, kernel_size=(1, 1))
                )
                self.dec.append(nn.Conv2d(dilation_channels, 1, kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))

                total_time_len += config.history_steps
                dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2

        # 解码器接收六层、每层25步特征，所以输入长度为6*25=150。
        self.end_conv_t1 = nn.Linear(total_time_len, 256)
        self.end_conv_t2 = nn.Linear(256, config.output_steps)

        # 归档权重中的层级系数。MADRDIF 的输出由下方 DIF 路径计算。
        self.layer_logits = nn.Parameter(torch.zeros(self.num_st_layers))
        self.layer_gate = nn.Sequential(
            nn.Linear(self.num_st_layers, self.num_st_layers),
            nn.ReLU(),
            nn.Linear(self.num_st_layers, self.num_st_layers),
        )
        nn.init.zeros_(self.layer_gate[-1].weight)
        nn.init.zeros_(self.layer_gate[-1].bias)
        self.receptive_field = receptive_field

    @staticmethod
    def support_reachability(
        observation_mask: torch.Tensor, supports: Tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """计算每张图对每个节点的“可观测邻居可达率”。

        对目标节点i，统计图s指向它的邻居中有多少仍然可观测。返回维度
        [B,4,N,1]，作为观测感知路由器最关键的先验信息。
        """
        observed_ratio = observation_mask[..., 0].mean(dim=1)
        reachability = []
        for support in supports:
            if support.dim() == 2:
                numerator = torch.matmul(observed_ratio, support)
                denominator = support.sum(dim=0, keepdim=True)
            else:
                numerator = torch.bmm(
                    observed_ratio.unsqueeze(1), support
                ).squeeze(1)
                denominator = support.sum(dim=1)
            reachability.append(numerator / denominator.clamp_min(1e-6))
        return torch.stack(reachability, dim=1).unsqueeze(-1).clamp(0.0, 1.0)

    def _prepare_inputs(
        self, values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """拆分速度、日内时段和星期，并把离散时间索引转换成嵌入。"""
        if values.dim() != 4 or values.size(-1) < 3:
            raise ValueError("values must have shape [batch, time, nodes, 3]")
        speed = values[..., :1]
        tod_index = (values[..., 1] * 288).long().clamp_(0, 287)
        dow_index = values[..., 2].long().clamp_(0, 6)
        return speed, self.T_i_D_emb[tod_index], self.D_i_W_emb[dow_index]

    def _frequency_graph(
        self,
        speed: torch.Tensor,
        forward_graph: torch.Tensor,
        time_of_day: torch.Tensor,
        day_of_week: torch.Tensor,
        observed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """根据速度频谱和时间上下文构造频域自适应图。

        先对速度做一次物理图传播，再进行FFT得到节点频谱；频谱与日内时段、
        星期嵌入融合后，通过节点相似度得到频域图，最后仅保留Top-K边。

        历史模式按配置恢复节点前缀。其余实验使用观测掩码恢复有效站点。
        """

        # 第一步：利用前向物理图预传播速度，使缺失节点获得邻域初始信息。
        if observed is None:
            frequency_signal = torch.einsum("wn,bcnt->bcwt", forward_graph, speed)
            restore_count = min(self.config.sampled_nodes, speed.size(2))
            frequency_signal[:, :, :restore_count] = speed[:, :, :restore_count]
        else:
            observed_speed = speed.masked_fill(~observed, 0)
            road_sum = torch.einsum("wn,bcnt->bcwt", forward_graph, observed_speed)
            road_mass = torch.einsum("wn,bcnt->bcwt", forward_graph, observed.to(speed.dtype))
            prefilled = road_sum / torch.where(road_mass > 0, road_mass, 1.0)
            frequency_signal = torch.where(observed, speed, prefilled)
        # 第二步：实数FFT得到13个非负频率分量，只保留幅值描述周期模式。
        spectrum = torch.abs(torch.fft.rfft(frequency_signal[:, 0], dim=-1))

        # 第三步：统计可靠性偏好低频占比，可学习可靠性补充数据驱动判断。
        # 门控仅在构图相似度上生效，不改变送入时空主干的速度特征。
        node_reliability = None
        if self.config.use_frequency_reliability_gate:
            spectral_energy = spectrum + 1e-6
            split = max(1, self.fft_len // 2)
            low_energy = spectral_energy[..., :split].mean(dim=-1, keepdim=True)
            high_energy = spectral_energy[..., split:].mean(dim=-1, keepdim=True)
            statistical_reliability = low_energy / (
                low_energy + high_energy + 1e-6
            )
            learned_reliability = self.freq_reliability(spectral_energy)
            blend = self.config.frequency_reliability_blend
            node_reliability = (
                blend * learned_reliability
                + (1.0 - blend) * statistical_reliability
            )

        spectrum = F.normalize(spectrum, p=2.0, dim=1, eps=1e-12)
        spectrum = F.normalize(spectrum, p=2.0, dim=2, eps=1e-12)

        # 第四步：将频谱表示与最后时刻的时段、星期上下文拼接。
        frequency_embedding = torch.matmul(spectrum, self.Ex1)
        temporal_context = torch.cat(
            (time_of_day[:, -1], day_of_week[:, -1]), dim=-1
        )
        node_context = torch.relu(
            self.linear_adp(torch.cat((frequency_embedding, temporal_context), dim=-1))
        )
        # 第五步：节点表示两两相乘得到有向相似度，并用频域可靠性净化边。
        projected = torch.einsum("bne,ek->bnk", self.drop(node_context), self.Wxabs)
        graph = torch.relu(torch.bmm(projected, node_context.transpose(1, 2)))
        if node_reliability is not None:
            edge_reliability = torch.bmm(
                node_reliability, node_reliability.transpose(1, 2)
            )
            gate_strength = torch.tanh(self.noise_gate_strength)
            graph = graph * (
                1.0 + gate_strength * (edge_reliability - 1.0)
            )

        # 第六步：仅保留每个节点最强的Top-K关系，并得到批次共享频域图。
        graph = keep_top_k(graph, self.subgraph_size).sum(dim=0)
        return torch.softmax(graph, dim=-1)

    def forward(
        self,
        values: torch.Tensor,
        forward_graph: torch.Tensor,
        backward_graph: torch.Tensor,
        observation_mask: torch.Tensor,
    ) -> torch.Tensor:
        """返回每个时空层的速度特征 [B, layers, N, T]。"""

        # ---------- 1. 输入准备与频域图构建 ----------
        speed, time_of_day, day_of_week = self._prepare_inputs(values)
        speed = speed.permute(0, 3, 2, 1)
        left_padding = max(self.receptive_field - speed.size(-1), 0)
        if left_padding:
            speed = F.pad(speed, (left_padding, 0, 0, 0))

        observed = None
        if self.config.use_observed_prefill:
            observed = observation_mask.permute(0, 3, 2, 1)
            if left_padding:
                observed = F.pad(observed, (left_padding, 0, 0, 0))
            observed = observed.bool()
        frequency_graph = self._frequency_graph(
            speed, forward_graph, time_of_day, day_of_week, observed
        )
        x = self.start_conv(speed)
        skip_features = []

        # ---------- 2. 六层局部-全局时空主干 ----------
        for layer_idx in range(self.num_st_layers):
            residual = x
            # 门控膨胀卷积：tanh(Filter) * sigmoid(Gate)，提取局部时间变化。
            local_filter = self.chomp[layer_idx](
                self.pointwise1[layer_idx](self.filter_convs[layer_idx](residual))
            )
            local_gate = self.chomp[layer_idx](
                self.pointwise2[layer_idx](self.gate_convs[layer_idx](residual))
            )
            local_feature = torch.tanh(local_filter) * torch.sigmoid(local_gate)
            # 时间注意力捕捉25个历史时刻之间的长程依赖。
            temporal_feature = self.tattn[layer_idx](residual)
            x = self.fcg[layer_idx](
                torch.cat((local_feature, temporal_feature), dim=1)
            )
            x = self.se[layer_idx](x)
            # 每层都产生一份[B,N,T]跳跃特征，供最后的层级融合使用。
            skip_features.append(self.dec[layer_idx](x).squeeze(1))

            # ---------- 3. 四图空间建模与观测感知路由 ----------
            latent_graph = self.dgl[layer_idx](x)
            supports = (
                forward_graph,
                backward_graph,
                frequency_graph,
                latent_graph,
            )
            # 观测可达率让不同缺失模式下的节点选择更可靠的图支撑。
            reachability = self.support_reachability(observation_mask, supports)
            graph_feature = self.gconv[layer_idx](x, supports, reachability)
            # 空间注意力补充图卷积难以覆盖的非局部节点关系。
            spatial_feature = self.attention[layer_idx](x)
            x = self.fc[layer_idx](
                torch.cat((graph_feature, spatial_feature), dim=1)
            )
            # 残差连接与BatchNorm稳定六层主干的优化。
            x = x + residual[..., -x.size(-1) :]
            x = self.bn[layer_idx](x)

        return torch.stack(skip_features, dim=1)


class MADRDIF(nn.Module):
    """Traffic spatial interpolation with graph routing and inter-scale fusion.

    The input is [batch, time, stations, 3] with normalized speed and two
    calendar features. Forward returns the reconstruction [batch, time,
    stations] and the per-depth decoder features.
    """

    def __init__(
        self,
        *,
        missing_speed_value: float,
        variant: str = "full",
        frequency_prefill: str = "observed",
        history_steps: int = 25,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        blocks: int = 3,
        layers_per_block: int = 2,
        graph_top_k: int = 10,
        feed_forward_dim: int = 256,
        attention_heads: int = 4,
    ) -> None:
        super().__init__()
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown MADRDIF variant: {variant}")
        if frequency_prefill not in ("observed", "historical"):
            raise ValueError(f"Unknown frequency prefill rule: {frequency_prefill}")
        self.variant = variant
        self.missing_speed_value = float(missing_speed_value)
        config = _EncoderConfig(
            history_steps=history_steps,
            output_steps=history_steps,
            residual_channels=residual_channels,
            dilation_channels=dilation_channels,
            blocks=blocks,
            layers_per_block=layers_per_block,
            graph_top_k=graph_top_k,
            feed_forward_dim=feed_forward_dim,
            attention_heads=attention_heads,
            use_observed_prefill=frequency_prefill == "observed",
        )
        self.model = _SpatioTemporalEncoder(config)
        self.model.gconv = nn.ModuleList(
            _StateAwareMultiGraphConv(layer, dilation_channels) for layer in self.model.gconv
        )
        self.num_scales = self.model.num_st_layers

        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.scale_router = nn.Sequential(
            nn.Linear(3 * self.num_scales, 2 * self.num_scales),
            nn.ReLU(),
            nn.Linear(2 * self.num_scales, self.num_scales),
        )
        nn.init.zeros_(self.scale_router[-1].weight)
        nn.init.zeros_(self.scale_router[-1].bias)
        self.scale_route_strength = nn.Parameter(torch.tensor(-2.2))
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)

        self.model.layer_logits.requires_grad_(False)
        self.model.layer_gate.requires_grad_(False)
        if variant == "wo_madr":
            self.model.gconv = nn.ModuleList(
                _FixedGraphFusion(layer) for layer in self.model.gconv
            )
        if variant == "wo_dif":
            self.scale_router.requires_grad_(False)
            self.scale_route_strength.requires_grad_(False)

    def _inter_scale_fusion(self, scale_stack: torch.Tensor) -> torch.Tensor:
        if self.variant == "wo_dif":
            return scale_stack
        magnitude = scale_stack.abs().mean(dim=(2, 3))
        spread = scale_stack.std(dim=(2, 3), unbiased=False)
        consensus = scale_stack.mean(dim=1, keepdim=True)
        disagreement = (scale_stack - consensus).abs().mean(dim=(2, 3))
        route_features = torch.cat((magnitude, spread, disagreement), dim=1)
        routed_weights = self.num_scales * torch.softmax(self.scale_router(route_features), dim=1)
        route_strength = torch.sigmoid(self.scale_route_strength)
        scale_weights = 1.0 + route_strength * (routed_weights - 1.0)
        return scale_stack * scale_weights[:, :, None, None]

    def forward(
        self,
        values: torch.Tensor,
        forward_graph: torch.Tensor,
        backward_graph: torch.Tensor,
        observation_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if observation_mask is None:
            missing = values.new_tensor(self.missing_speed_value)
            observation_mask = (~torch.isclose(values[..., :1], missing, rtol=0.0, atol=1e-6))
        scales = self.model(values, forward_graph, backward_graph, observation_mask.to(values.dtype))
        weighted_scales = self._inter_scale_fusion(scales)
        decoder_input = torch.cat(list(weighted_scales.unbind(dim=1)), dim=-1)
        reconstruction = self.model.end_conv_t2(
            F.relu(self.model.end_conv_t1(F.relu(decoder_input)))
        ).permute(0, 2, 1)
        return reconstruction, weighted_scales.permute(1, 0, 3, 2)
