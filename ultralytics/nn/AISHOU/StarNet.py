# import torch
# import torch.nn as nn
# from timm.models.layers import DropPath
#
# def autopad(k, p=None, d=1):  # kernel, padding, dilation
#     """Pad to 'same' shape outputs."""
#     if d > 1:
#         k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
#     if p is None:
#         p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
#     return p
#
#
# class Conv(nn.Module):
#     """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
#     default_act = nn.SiLU()  # default activation
#
#     def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
#         """Initialize Conv layer with given arguments including activation."""
#         super().__init__()
#         self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
#         self.bn = nn.BatchNorm2d(c2)
#         self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
#
#     def forward(self, x):
#         """Apply convolution, batch normalization and activation to input tensor."""
#         return self.act(self.bn(self.conv(x)))
#
#     def forward_fuse(self, x):
#         """Perform transposed convolution of 2D data."""
#         return self.act(self.conv(x))
#
# class ConvBN(torch.nn.Sequential):
#     def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
#         super().__init__()
#         self.add_module('conv', torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
#         if with_bn:
#             self.add_module('bn', torch.nn.BatchNorm2d(out_planes))
#             torch.nn.init.constant_(self.bn.weight, 1)
#             torch.nn.init.constant_(self.bn.bias, 0)
#
# class StarsBlock(nn.Module):
#     def __init__(self, dim, mlp_ratio=3, drop_path=0.):
#         super().__init__()
#         self.dwconv = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=True)
#         self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
#         self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
#         self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
#         self.dwconv2 = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=False)
#         self.act = nn.ReLU6()
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#     def forward(self, x):
#         # If input channels don't match expected, adjust
#         input = x
#         x = self.dwconv(x)
#         x1, x2 = self.f1(x), self.f2(x)
#         x = self.act(x1) * x2
#         x = self.dwconv2(self.g(x))
#         x = input + self.drop_path(x)
#         return x
#
# class Bottleneck_StarsBlock(nn.Module):
#     """Standard bottleneck."""
#
#     def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
#         super().__init__()
#         c_ = int(c2 * e)  # hidden channels
#         self.cv1 = StarsBlock(c1)
#         self.cv2 = Conv(c_, c2, k[1], 1, g=g)
#         self.add = shortcut and c1 == c2
#
#     def forward(self, x):
#         # If input channels don't match expected, adjust
#         return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
#
# class C2f_StarsBlock(nn.Module):
#     """Faster Implementation of CSP Bottleneck with 2 convolutions."""
#
#     def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
#         super().__init__()
#         self.c = int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, 2 * self.c, 1, 1)
#         self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
#         self.m = nn.ModuleList(Bottleneck_StarsBlock(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
#
#     def forward(self, x):
#         # If input channels don't match expected, adjust
#         y = list(self.cv1(x).chunk(2, 1))
#         y.extend(m(y[-1]) for m in self.m)
#         return self.cv2(torch.cat(y, 1))
#
#     def forward_split(self, x):
#         """Forward pass using split() instead of chunk()."""
#         y = list(self.cv1(x).split((self.c, self.c), 1))
#         y.extend(m(y[-1]) for m in self.m)
#         return self.cv2(torch.cat(y, 1))
#
# # class C3(nn.Module):
# #     """CSP Bottleneck with 3 convolutions."""
# #
# #     def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
# #         super().__init__()
# #         c_ = int(c2 * e)  # hidden channels
# #         self.cv1 = GUConv(c1, c_, 1, 1)
# #         self.cv2 = GUConv(c1, c_, 1, 1)
# #         self.cv3 = GUConv(2 * c_, c2, 1)  # optional act=FReLU(c2)
# #         self.m = nn.Sequential(*(Bottleneck_StarsBlock(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))
# #
# #     def forward(self, x):
# #         # If input channels don't match expected, adjust
# #         if x.shape[1]!= self.cv1.conv.in_channels:
# #             x = x[:, :self.cv1.conv.in_channels]
# #         return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
# #
# # class C3k(C3):
# #     """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""
# #
# #     def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
# #         super().__init__(c1, c2, n, shortcut, g, e)
# #         c_ = int(c2 * e)  # hidden channels
# #         self.m = nn.Sequential(*(Bottleneck_StarsBlock(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
# #
# # class C3k2StarNet(C2f_StarsBlock):
# #     """Faster Implementation of CSP Bottleneck with 2 convolutions."""
# #
# #     def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
# #         super().__init__(c1, c2, n, shortcut, g, e)
# #         self.m = nn.ModuleList(
# #             C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_StarsBlock(self.c, self.c, shortcut, g) for _ in range(n)
# #         )