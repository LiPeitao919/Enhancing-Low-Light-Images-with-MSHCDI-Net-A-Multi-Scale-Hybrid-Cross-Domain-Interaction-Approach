import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numbers


##########################################################################
## Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, C // self.num_heads, H * W).permute(1, 0, 2, 3, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).reshape(B, C, H, W)
        out = self.proj(out)
        return out


##########################################################################

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################

class PatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(PatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        return x, H, W


##########################################################################

class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
class umer(nn.Module):
    def __init__(self,
                 UNet,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[1, 1, 2, 2],
                 num_refinement_blocks=1,
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.6,
                 bias=False,
                 LayerNorm_type='WithBias'
                 ):
        super(umer, self).__init__()

        self.patch_embed = PatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(
            *[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type) for _
              in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2
        self.encoder_level2 = nn.Sequential(
            *[TransformerBlock(dim=dim * 2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type)
              for _ in range(num_blocks[1])])

        self.down2_3 = Downsample(dim * 2)  ## From Level 2 to Level 3
        self.encoder_level3 = nn.Sequential(
            *[TransformerBlock(dim=dim * 4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type)
              for _ in range(num_blocks[2])])

        self.down3_4 = Downsample(dim * 4)  ## From Level 3 to Level 4
        self.latent = nn.Sequential(
            *[TransformerBlock(dim=dim * 8, num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type)
              for _ in range(num_blocks[3])])

        self.up4_3 = Upsample(dim * 8)  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(
            *[TransformerBlock(dim=dim * 4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type)
              for _ in range(num_blocks[2])])

        self.up3_2 = Upsample(dim * 4)  ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(
            *[TransformerBlock(dim=dim * 2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type)
              for _ in range(num_blocks[1])])

        self.up2_1 = Upsample(dim * 2)  ## From Level 2 to Level 1
        self.reduce_chan_level1 = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.decoder_level1 = nn.Sequential(
            *[TransformerBlock(dim=dim * 2, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                               LayerNorm_type=LayerNorm_type) for _
              in range(num_blocks[0])])
        self.refinement = nn.Sequential(
            *[TransformerBlock(dim=dim * 2, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor,
                               bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_refinement_blocks)])

        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        # 添加 UNet 模块
        self.unet = UNet
        self.reduce_chan_enc1 = nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=bias)
        self.reduce_chan_enc2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=3, padding=1, bias=bias)
        self.reduce_chan_enc3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=3, padding=1, bias=bias)
        self.reduce_chan_enc4 = nn.Conv2d(dim * 16, dim * 8, kernel_size=3, padding=1, bias=bias)

        self.res_block1 = CFF(6, 6)
        self.res_block2 = CFF(6, 6)
        self.res_block3 = CFF(6, 6)
        self.res_block4 = CFF(6, 6)
        self.res_block5 = CFF(6, 6)
        self.reduce_chan = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=3, padding=1)
        self.color1 = ColorRecovery(3)
        self.color2 = ColorRecovery(3)
        self.color3 = ColorRecovery(3)
        self.color4 = ColorRecovery(3)

    def forward(self, inp_img):
        unet_output, enc1, enc2, enc3, enc4 = self.unet(inp_img)

        x, H, W = self.patch_embed(inp_img)

        out_enc_level1 = self.encoder_level1(x) #48
        out_enc_level1 = torch.cat([out_enc_level1, enc1], dim=1) #96
        out_enc_level1 = self.reduce_chan_enc1(out_enc_level1) #48
        inp_enc_level2 = self.down1_2(out_enc_level1)

        out_enc_level2 = self.encoder_level2(inp_enc_level2)
        out_enc_level2 = torch.cat([out_enc_level2, enc2], dim=1)
        out_enc_level2 = self.reduce_chan_enc2(out_enc_level2)
        inp_enc_level3 = self.down2_3(out_enc_level2)

        out_enc_level3 = self.encoder_level3(inp_enc_level3)
        out_enc_level3 = torch.cat([out_enc_level3, enc3], dim=1)
        out_enc_level3 = self.reduce_chan_enc3(out_enc_level3)
        inp_enc_level4 = self.down3_4(out_enc_level3)

        latent = self.latent(inp_enc_level4)
        latent = torch.cat([latent, enc4], dim=1)
        latent = self.reduce_chan_enc4(latent)

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], dim=1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)

        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], dim=1)

        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)

        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], dim=1)

        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)
        out = self.output(out_dec_level1)
        out = torch.cat([out, unet_output], dim=1)
        # out = self.reduce_chan(out)
        out = self.res_block1(out)
        out = self.res_block2(out)
        out = self.res_block3(out)
        out = self.res_block4(out)
        out = self.res_block5(out)
        out = self.reduce_chan(out)
        out = out + inp_img
        out = self.color1(out)
        out = self.color2(out)
        out = self.color3(out)
        out = self.color4(out)
        final_out = out + inp_img
        return final_out


class CFF(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CFF, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity  # 残差连接
        out = self.relu(out)  # 最终输出

        return out

class ColorRecovery(nn.Module):
    def __init__(self, in_channels):
        super(ColorRecovery, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1)
        self.activation = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1)

    def forward(self, x):
        identity = x  # 保存输入以进行残差连接
        out = self.conv1(x)
        out = self.activation(out)
        out = self.conv2(out)

        return out + identity


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super(UNet, self).__init__()

        # 编码器部分
        self.enc1 = self.conv_block(in_channels, 48)
        self.enc2 = self.conv_block(48, 96)
        self.enc3 = self.conv_block(96, 192)
        self.enc4 = self.conv_block(192, 384)

        # 中间部分
        self.middle = self.conv_block(384, 768)

        # 解码器部分
        self.up4 = self.upconv_block(768, 384)
        self.dec4 = self.conv_block(768, 384)
        self.up3 = self.upconv_block(384, 192)
        self.dec3 = self.conv_block(384, 192)
        self.up2 = self.upconv_block(192, 96)
        self.dec2 = self.conv_block(192, 96)
        self.up1 = self.upconv_block(96, 48)
        self.dec1 = self.conv_block(96, 48)

        # 输出层
        self.out_conv = nn.Conv2d(48, out_channels, kernel_size=3, padding=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 编码器
        enc1 = self.enc1(x)
        enc2 = self.enc2(F.interpolate(enc1, scale_factor=0.5, mode='bilinear', align_corners=False))
        enc3 = self.enc3(F.interpolate(enc2, scale_factor=0.5, mode='bilinear', align_corners=False))
        enc4 = self.enc4(F.interpolate(enc3, scale_factor=0.5, mode='bilinear', align_corners=False))

        # 中间层
        middle = self.middle(F.interpolate(enc4, scale_factor=0.5, mode='bilinear', align_corners=False))

        # 解码器
        up4 = self.up4(middle)
        dec4 = self.dec4(torch.cat([up4, enc4], dim=1))
        up3 = self.up3(dec4)
        dec3 = self.dec3(torch.cat([up3, enc3], dim=1))
        up2 = self.up2(dec3)
        dec2 = self.dec2(torch.cat([up2, enc2], dim=1))
        up1 = self.up1(dec2)
        dec1 = self.dec1(torch.cat([up1, enc1], dim=1))

        # 输出
        out = self.out_conv(dec1)
        # print(f"out shape: {out.shape}, channels: {out.shape[-2]}")
        # print(f"enc1 shape: {enc1.shape}, channels: {enc1.shape[-2]}")
        # print(f"enc2 shape: {enc2.shape}, channels: {enc2.shape[-2]}")
        # print(f"enc3 shape: {enc3.shape}, channels: {enc3.shape[-2]}")
        # print(f"enc4 shape: {enc4.shape}, channels: {enc4.shape[-2]}")
        # print(f"dec1 shape: {enc1.shape}, channels: {enc1.shape[-2]}")
        # print(f"dec2 shape: {enc2.shape}, channels: {enc2.shape[-2]}")
        # print(f"dec3 shape: {enc3.shape}, channels: {enc3.shape[-2]}")
        # print(f"dec4 shape: {enc4.shape}, channels: {enc4.shape[-2]}")
        return out, enc1, enc2, enc3, enc4

def weights_init_kaiming(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        torch.nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)


def weights_init_layernorm(m):
    if isinstance(m, (BiasFree_LayerNorm, WithBias_LayerNorm)):
        torch.nn.init.constant_(m.weight, 1)
        if hasattr(m, 'bias') and m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)


def weights_init_xavier(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)


def initialize_weights(model):
    for m in model.modules():
        weights_init_kaiming(m)
        weights_init_layernorm(m)
        weights_init_xavier(m)


model = umer(UNet())
initialize_weights(model)

if __name__ == "__main__":
    model = umer(UNet()).cuda(0)
    img = torch.randn((2, 3, 256, 256)).cuda(0)
    output = model(img)
    print(f"Output shape: {output.shape}")
    torch.cuda.empty_cache()
