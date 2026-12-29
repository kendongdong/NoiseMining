import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ConvLSTM(nn.Module):
    def __init__(self):
        super(ConvLSTM, self).__init__()
        # conv1
        self.conv1_1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True)
        self.relu1_1 = nn.ReLU(inplace=True)
        self.conv1_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True)
        self.relu1_2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 1/2    2 layers
        # conv2
        self.conv2_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True)
        self.relu2_1 = nn.ReLU(inplace=True)
        self.conv2_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128, eps=1e-05, momentum=0.1, affine=True)
        self.relu2_2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 1/4   2 layers
        # conv3
        self.conv3_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True)
        self.relu3_1 = nn.ReLU(inplace=True)
        self.conv3_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True)
        self.relu3_2 = nn.ReLU(inplace=True)
        self.conv3_3 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3_3 = nn.BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True)
        self.relu3_3 = nn.ReLU(inplace=True)
        self.conv3_4 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3_4 = nn.BatchNorm2d(256, eps=1e-05, momentum=0.1, affine=True)
        self.relu3_4 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 1/8   4 layers
        # conv4
        self.conv4_1 = nn.Conv2d(256, 512, 3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu4_1 = nn.ReLU(inplace=True)
        self.conv4_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4_2 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu4_2 = nn.ReLU(inplace=True)
        self.conv4_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4_3 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu4_3 = nn.ReLU(inplace=True)
        self.conv4_4 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4_4 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu4_4 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)  # 1/16      4 layers
        # conv5
        self.conv5_1 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_1 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu5_1 = nn.ReLU(inplace=True)
        self.conv5_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_2 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu5_2 = nn.ReLU(inplace=True)
        self.conv5_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_3 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu5_3 = nn.ReLU(inplace=True)
        self.conv5_4 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_4 = nn.BatchNorm2d(512, eps=1e-05, momentum=0.1, affine=True)
        self.relu5_4 = nn.ReLU(inplace=True)
        # side outputs
        self.conv5_c = nn.Conv2d(512, 64, 3, padding=1)
        self.conv4_c = nn.Conv2d(512, 64, 3, padding=1)
        self.conv3_c = nn.Conv2d(256, 64, 3, padding=1)
        self.conv2_c = nn.Conv2d(128, 64, 3, padding=1)
        # down sample
        self.down = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        # ConvLSTM cells
        self.conv_cell2 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell3 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell4 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell5 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)

        # Preserve the original parameter names and registration order for checkpoints.
        for level in range(2, 6):
            for rate in (1, 3, 5, 7):
                suffix = f'{rate}_{level}'
                self.add_module('Atrous_c' + suffix, nn.Conv2d(64, 64, 3, padding=rate, dilation=rate))
                self.add_module('Atrous_b' + suffix, nn.BatchNorm2d(64))
                self.add_module('Atrous_r' + suffix, nn.ReLU(inplace=True))
            self.add_module(f'Aconv_{level}', nn.Conv2d(64 * 5, 64, 1))

        for level in range(2, 6):
            self.add_module(f'conv_fcn2_{level}', nn.Conv2d(64, 64, 1))
            self.add_module(f'conv_h_{level}', nn.Conv2d(64, 64, 1))
            self.add_module(f'pool_avg_{level}', nn.AvgPool2d(64, stride=2, ceil_mode=True))
            self.add_module(f'conv_c_{level}', nn.Conv2d(64, 64, 1))

        self.prediction = nn.Conv2d(64, 2, 1, padding=0)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def convlstm_cell(self, A, new_c):
        (ai, af, ao, ag) = torch.split(A, A.size()[1] // 4, dim=1)
        i = torch.sigmoid(ai)
        f = torch.sigmoid(af)
        o = torch.sigmoid(ao)
        g = torch.tanh(ag)
        new_c = f * new_c + i * g
        new_h = o * torch.tanh(new_c)
        return new_c, new_h

    def _multi_scale(self, x, level):
        branches = [x]
        for rate in (1, 3, 5, 7):
            suffix = f'{rate}_{level}'
            conv = getattr(self, 'Atrous_c' + suffix)
            bn = getattr(self, 'Atrous_b' + suffix)
            relu = getattr(self, 'Atrous_r' + suffix)
            branches.append(relu(bn(conv(x))))
        return getattr(self, f'Aconv_{level}')(torch.cat(branches, dim=1))

    def _attend(self, x, hidden, level):
        context = getattr(self, f'conv_fcn2_{level}')(x) + getattr(self, f'conv_h_{level}')(hidden)
        context = getattr(self, f'pool_avg_{level}')(context)
        scores = getattr(self, f'conv_c_{level}')(context)
        return (F.softmax(scores, dim=1) * 64) * x

    def forward(self, x):
        h = x
        h = self.relu1_1(self.bn1_1(self.conv1_1(h)))
        h = self.relu1_2(self.bn1_2(self.conv1_2(h)))
        h = self.pool1(h)
        pool1 = h

        h = self.relu2_1(self.bn2_1(self.conv2_1(h)))
        h = self.relu2_2(self.bn2_2(self.conv2_2(h)))
        h = self.pool2(h)
        pool2 = h

        h = self.relu3_1(self.bn3_1(self.conv3_1(h)))
        h = self.relu3_2(self.bn3_2(self.conv3_2(h)))
        h = self.relu3_3(self.bn3_3(self.conv3_3(h)))
        h = self.relu3_4(self.bn3_4(self.conv3_4(h)))
        h = self.pool3(h)
        pool3 = h

        h = self.relu4_1(self.bn4_1(self.conv4_1(h)))
        h = self.relu4_2(self.bn4_2(self.conv4_2(h)))
        h = self.relu4_3(self.bn4_3(self.conv4_3(h)))
        h = self.relu4_4(self.bn4_4(self.conv4_4(h)))
        h = self.pool4(h)
        pool4 = h

        h = self.relu5_1(self.bn5_1(self.conv5_1(h)))
        h = self.relu5_2(self.bn5_2(self.conv5_2(h)))
        h = self.relu5_3(self.bn5_3(self.conv5_3(h)))
        h = self.relu5_4(self.bn5_4(self.conv5_4(h)))
        pool5 = h

        # side out
        pool1 = self.down(pool1)

        pool2 = self.conv2_c(pool2)
        pool2 = pool2 + pool1

        pool3 = self.conv3_c(pool3)
        pool3 = F.interpolate(pool3, scale_factor=2, mode='bilinear', align_corners=False)

        pool4 = self.conv4_c(pool4)
        pool4 = F.interpolate(pool4, scale_factor=2, mode='bilinear', align_corners=False)
        pool4 = F.interpolate(pool4, scale_factor=2, mode='bilinear', align_corners=False)

        pool5 = self.conv5_c(pool5)
        pool5 = F.interpolate(pool5, scale_factor=2, mode='bilinear', align_corners=False)
        pool5 = F.interpolate(pool5, scale_factor=2, mode='bilinear', align_corners=False)
        pool5 = pool5 + pool4 + pool3

        features = []
        for level, x in enumerate((pool2, pool3, pool4, pool5), start=2):
            cell = getattr(self, f'conv_cell{level}')
            gates = cell(torch.cat((x, x), dim=1))
            state, hidden = self.convlstm_cell(gates, x)
            features.append(self._multi_scale(hidden, level))

        # Carry the level-5 cell state into the top-down fusion.
        f2, f3, f4, f5 = features
        hidden = f5
        inputs = (f5, f4 + f5, f4 + f5 + f3, f2 + f4 + f5 + f3)
        for level, x in zip((5, 4, 3, 2), inputs):
            attended = self._attend(x, hidden, level)
            gates = self.conv_cell(torch.cat((attended, hidden), dim=1))
            state, hidden = self.convlstm_cell(gates, state)

        return F.interpolate(self.prediction(hidden), scale_factor=4, mode='bilinear', align_corners=False)

    def copy_params_from_vgg19_bn(self, vgg19_bn):
        features = [
            self.conv1_1, self.bn1_1, self.relu1_1,
            self.conv1_2, self.bn1_2, self.relu1_2,
            self.pool1,
            self.conv2_1, self.bn2_1, self.relu2_1,
            self.conv2_2, self.bn2_2, self.relu2_2,
            self.pool2,
            self.conv3_1, self.bn3_1, self.relu3_1,
            self.conv3_2, self.bn3_2, self.relu3_2,
            self.conv3_3, self.bn3_3, self.relu3_3,
            self.conv3_4, self.bn3_4, self.relu3_4,
            self.pool3,
            self.conv4_1, self.bn4_1, self.relu4_1,
            self.conv4_2, self.bn4_2, self.relu4_2,
            self.conv4_3, self.bn4_3, self.relu4_3,
            self.conv4_4, self.bn4_4, self.relu4_4,
            self.pool4,
            self.conv5_1, self.bn5_1, self.relu5_1,
            self.conv5_2, self.bn5_2, self.relu5_2,
            self.conv5_3, self.bn5_3, self.relu5_3,
            self.conv5_4, self.bn5_4, self.relu5_4,
        ]
        for source, destination in zip(vgg19_bn.features, features):
            if isinstance(source, (nn.Conv2d, nn.BatchNorm2d)):
                destination.load_state_dict(source.state_dict())


def memorynet(pretrained=True):
    network = ConvLSTM()
    if pretrained:
        backbone = models.vgg19_bn(weights=models.VGG19_BN_Weights.DEFAULT)
        network.copy_params_from_vgg19_bn(backbone)
    return network
