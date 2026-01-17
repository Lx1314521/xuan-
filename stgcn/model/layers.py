import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class Align(nn.Module):
    """Align channels by 1x1 conv or zero-padding."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.align_conv = nn.Conv2d(in_channels=c_in, out_channels=c_out, kernel_size=(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.c_in > self.c_out:
            return self.align_conv(x)
        if self.c_in < self.c_out:
            b, _, t, v = x.shape
            pad = torch.zeros((b, self.c_out - self.c_in, t, v), device=x.device, dtype=x.dtype)
            return torch.cat([x, pad], dim=1)
        return x


class CausalConv2d(nn.Conv2d):
    """2D causal convolution along temporal dimension."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        enable_padding: bool = False,
        dilation=1,
        groups=1,
        bias=True,
    ):
        kernel_size = nn.modules.utils._pair(kernel_size)
        stride = nn.modules.utils._pair(stride)
        dilation = nn.modules.utils._pair(dilation)
        if enable_padding:
            self.__padding = [int((kernel_size[i] - 1) * dilation[i]) for i in range(len(kernel_size))]
        else:
            self.__padding = 0
        self.left_padding = nn.modules.utils._pair(self.__padding)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.__padding != 0:
            x = F.pad(x, (self.left_padding[1], 0, self.left_padding[0], 0))
        return super().forward(x)


class TemporalConvLayer(nn.Module):
    def __init__(self, Kt: int, c_in: int, c_out: int, n_vertex: int, act_func: str):
        super().__init__()
        self.Kt = int(Kt)
        self.c_out = int(c_out)
        self.align = Align(c_in, c_out)

        if act_func in {"glu", "gtu"}:
            out_channels = 2 * c_out
        else:
            out_channels = c_out
        self.causal_conv = CausalConv2d(
            in_channels=c_in,
            out_channels=out_channels,
            kernel_size=(Kt, 1),
            enable_padding=False,
            dilation=1,
        )

        self.act_func = act_func
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU()
        self.silu = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.align(x)[:, :, self.Kt - 1 :, :]
        x_conv = self.causal_conv(x)

        if self.act_func in {"glu", "gtu"}:
            x_p = x_conv[:, : self.c_out, :, :]
            x_q = x_conv[:, -self.c_out :, :, :]
            if self.act_func == "glu":
                return torch.mul((x_p + x_in), self.sigmoid(x_q))
            return torch.mul(self.tanh(x_p + x_in), self.sigmoid(x_q))

        if self.act_func == "relu":
            return self.relu(x_conv + x_in)
        if self.act_func == "leaky_relu":
            return self.leaky_relu(x_conv + x_in)
        if self.act_func == "silu":
            return self.silu(x_conv + x_in)
        raise NotImplementedError(f"Activation {self.act_func} is not implemented.")


class ChebGraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, Ks: int, gso: torch.Tensor, bias: bool):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.Ks = int(Ks)
        self.gso = gso

        self.weight = nn.Parameter(torch.FloatTensor(self.Ks, self.c_in, self.c_out))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(self.c_out))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, V] -> [B, T, V, C]
        x = torch.permute(x, (0, 2, 3, 1))

        if self.Ks <= 0:
            raise ValueError(f"Ks must be positive, got {self.Ks}")

        x_0 = x
        x_list = [x_0]
        if self.Ks >= 2:
            x_1 = torch.einsum("hi,btij->bthj", self.gso, x)
            x_list.append(x_1)
        for k in range(2, self.Ks):
            x_list.append(torch.einsum("hi,btij->bthj", 2 * self.gso, x_list[k - 1]) - x_list[k - 2])

        x_stack = torch.stack(x_list, dim=2)  # [B, T, Ks, V, C]
        out = torch.einsum("btkhi,kij->bthj", x_stack, self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out


class GraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, gso: torch.Tensor, bias: bool):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.gso = gso

        self.weight = nn.Parameter(torch.FloatTensor(self.c_in, self.c_out))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(self.c_out))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, V] -> [B, T, V, C]
        x = torch.permute(x, (0, 2, 3, 1))
        first = torch.einsum("hi,btij->bthj", self.gso, x)
        out = torch.einsum("bthi,ij->bthj", first, self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out


class GraphConvLayer(nn.Module):
    def __init__(self, graph_conv_type: str, c_in: int, c_out: int, Ks: int, gso: torch.Tensor, bias: bool):
        super().__init__()
        self.graph_conv_type = graph_conv_type
        self.align = Align(c_in, c_out)
        if graph_conv_type == "cheb_graph_conv":
            self.conv = ChebGraphConv(c_out, c_out, Ks, gso, bias)
        elif graph_conv_type == "graph_conv":
            self.conv = GraphConv(c_out, c_out, gso, bias)
        else:
            raise ValueError(f"Unknown graph_conv_type: {graph_conv_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = self.align(x)
        x_gc = self.conv(x_in).permute(0, 3, 1, 2)
        return x_gc + x_in


class STConvBlock(nn.Module):
    """STConv block: T-G-T-N-D."""

    def __init__(
        self,
        Kt: int,
        Ks: int,
        n_vertex: int,
        last_block_channel: int,
        channels,
        act_func: str,
        graph_conv_type: str,
        gso: torch.Tensor,
        bias: bool,
        droprate: float,
    ):
        super().__init__()
        self.tmp_conv1 = TemporalConvLayer(Kt, last_block_channel, channels[0], n_vertex, act_func)
        self.graph_conv = GraphConvLayer(graph_conv_type, channels[0], channels[1], Ks, gso, bias)
        self.tmp_conv2 = TemporalConvLayer(Kt, channels[1], channels[2], n_vertex, act_func)
        self.tc2_ln = nn.LayerNorm([n_vertex, channels[2]])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tmp_conv1(x)
        x = self.graph_conv(x)
        x = self.relu(x)
        x = self.tmp_conv2(x)
        x = self.tc2_ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.dropout(x)


class OutputBlock(nn.Module):
    """Output block: T-N-F-F."""

    def __init__(
        self,
        Ko: int,
        last_block_channel: int,
        channels,
        end_channel: int,
        n_vertex: int,
        act_func: str,
        bias: bool,
        droprate: float,
    ):
        super().__init__()
        self.tmp_conv1 = TemporalConvLayer(Ko, last_block_channel, channels[0], n_vertex, act_func)
        self.fc1 = nn.Linear(in_features=channels[0], out_features=channels[1], bias=bias)
        self.fc2 = nn.Linear(in_features=channels[1], out_features=end_channel, bias=bias)
        self.tc1_ln = nn.LayerNorm([n_vertex, channels[0]])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=droprate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tmp_conv1(x)
        x = self.tc1_ln(x.permute(0, 2, 3, 1))
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x).permute(0, 3, 1, 2)

