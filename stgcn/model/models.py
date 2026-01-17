import torch
import torch.nn as nn

from model import layers


class STGCN(nn.Module):
    """
    STGCN backbone.

    Structure: (T-G-T-N-D) * stblock_num, then output head.
    """

    def __init__(self, args, blocks, n_vertex: int):
        super().__init__()
        modules = []
        for l in range(len(blocks) - 3):
            modules.append(
                layers.STConvBlock(
                    args.Kt,
                    args.Ks,
                    n_vertex,
                    blocks[l][-1],
                    blocks[l + 1],
                    args.act_func,
                    args.graph_conv_type,
                    args.gso,
                    args.enable_bias,
                    args.droprate,
                )
            )
        self.st_blocks = nn.Sequential(*modules)

        Ko = args.n_his - (len(blocks) - 3) * 2 * (args.Kt - 1)
        self.Ko = int(Ko)

        if self.Ko > 1:
            self.output = layers.OutputBlock(
                self.Ko,
                blocks[-3][-1],
                blocks[-2],
                blocks[-1][0],
                n_vertex,
                args.act_func,
                args.enable_bias,
                args.droprate,
            )
            self.head = None
        elif self.Ko == 0:
            # x: [B, C, 1, V] -> [B, V, C] -> ...
            self.output = None
            self.head = nn.Sequential(
                nn.Linear(in_features=blocks[-3][-1], out_features=blocks[-2][0], bias=args.enable_bias),
                nn.ReLU(),
                nn.Dropout(p=args.droprate),
                nn.Linear(in_features=blocks[-2][0], out_features=blocks[-1][0], bias=args.enable_bias),
            )
        else:
            raise ValueError(f"Invalid Ko computed: {self.Ko}. Check n_his/Kt/stblock_num.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.st_blocks(x)
        if self.Ko > 1:
            return self.output(x)
        # Ko == 0
        x = x.permute(0, 2, 3, 1)  # [B, 1, V, C]
        x = self.head(x).permute(0, 3, 1, 2)
        return x


class STGCNChebGraphConv(STGCN):
    """
    Backward-compatible alias. Actual behavior is controlled by args.graph_conv_type.
    """

    pass


class STGCNGraphConv(STGCN):
    """
    Backward-compatible alias. Actual behavior is controlled by args.graph_conv_type.
    """

    pass

