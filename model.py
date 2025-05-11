# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class response_estimator(nn.Module):
    def __init__(self, c_m, b_m, c_m_train, b_m_train):
        super(response_estimator, self).__init__()
        # dim [num_det, ]
        self.c_m = nn.Parameter(torch.tensor(c_m, dtype=torch.float), requires_grad=c_m_train)
        self.b_m = nn.Parameter(torch.tensor(b_m, dtype=torch.float), requires_grad=b_m_train)

    def forward(self, det_id):
        return torch.clamp(self.c_m[det_id], min=1e-8), torch.sigmoid(self.b_m[det_id])
