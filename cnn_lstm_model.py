# cnn_lstm_model.py
import torch
import torch.nn as nn
from torchvision import models

class CNN_LSTM(nn.Module):
    def __init__(self, num_classes=12, cnn_feature_dim=576, hidden_dim=128):
        super(CNN_LSTM, self).__init__()
        # Use MobileNetV3 small backbone
        self.cnn = models.mobilenet_v3_small(pretrained=True)
        self.cnn.classifier = nn.Identity()
        self.lstm = nn.LSTM(cnn_feature_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):  # x: [B, T, C, H, W]
        B, T, C, H, W = x.size()
        x = x.view(B*T, C, H, W)
        with torch.no_grad():
            feats = self.cnn(x)
        feats = feats.view(B, T, -1)
        out, _ = self.lstm(feats)
        out = self.fc(out[:, -1, :])
        return out